# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Activation operations shared by denoisers.

Owned inputs use x_list through the dispatch boundary. In-place operations borrow
their destination; residuals, weights and conditioning are always borrowed. Math
contracts are explicit: split-half RMS/RoPE rounds after normalization, matrix
RoPE keeps FP32 until its final cast, and complex RoPE rounds before rotation.
Whole-head normalization and compact rotary layouts remain model supplied.
"""
import collections
import weakref
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from mmgp import cuda_graphs, offload, quant_router
from . import chunk_rows, int8_backend, kernel_policy, native_ops
from .dispatch import choose, cuda_inference, device_supported, packed_fma, take

try:
    from . import denoiser_triton as _triton
except (ImportError, OSError, RuntimeError):
    _triton = None
try:  # the same fusions reading and writing BF16 as bits, for GPUs below the BF16 floor (compute capability 7.5)
    from . import denoiser_bits_triton as _bits_triton
except (ImportError, OSError, RuntimeError):
    _bits_triton = None

try:  # the split-half norm + RoPE fused with the staged SageAttention 2 quantization of q and k
    from . import qk_quant_triton as _qk_quant
except (ImportError, OSError, RuntimeError):
    _qk_quant = None

try:
    from . import adaln_triton as _adaln_triton
except (ImportError, OSError):
    _adaln_triton = None

try:  # a LoRA's output pass, alone or with the SwiGLU that reads its output
    from . import lora_triton as _lora_triton
except (ImportError, OSError, RuntimeError):
    _lora_triton = None
_LORA_DTYPES = (torch.bfloat16, torch.float16)

try:
    from comfy_kitchen import rms_rope_split_half_ as _kitchen_rms_rope
except (ImportError, OSError, RuntimeError):
    _kitchen_rms_rope = None
except ValueError as exc:
    if not str(exc).startswith("infer_schema(func):"):
        raise
    _kitchen_rms_rope = None


def can_linear(layer, x, *, dtypes=(torch.bfloat16,), act=None):
    """Whether layer(x) can run through the INT8 backend's fused kernel, with the input operation act ('gelu' needs WGPKernels), or, with act, through
    another weight format that declares it (mmgp quant_router.fused_input: the bits of act then the linear)."""
    return int8_backend.can_fuse_linear(layer, x, dtypes=dtypes, act=act) or act is not None and x.dtype in dtypes and quant_router.fused_input(layer, x, act)


def linear(layer, x_list, **fusion):
    """Use the shared qtype implementation and normal module hooks."""
    if not fusion:
        return layer(take(x_list))
    x, act = take(x_list), fusion.get("input_act")
    if act is not None and not int8_backend.can_fuse_linear(layer, x, act=act) and quant_router.fused_input(layer, x, act):
        return quant_router.fused_linear(layer, x, **fusion)
    return int8_backend.linear_with_fusion(layer, x, **fusion)


def _lora_output(out, y, factor, scale, rank_first):
    if not (_lora_triton is not None and cuda_inference(out, dtypes=_LORA_DTYPES) and _lora_triton.supported(out, y, factor, rank_first)
            and choose("LoRA Output", owned_triton=True)):
        return False
    _lora_triton.add_(out, y, factor, scale, rank_first)
    return True


_lora_output.device_scale = _lora_triton is not None
offload.register_lora_output(_lora_output)
if _triton is not None:  # the row stores of CUDA graph loops over row ranges (offload's RowSource preparation)
    from . import row_loop_triton as _row_loop_triton
    offload.register_row_store_at(_row_loop_triton.store_rows_at)
    offload.register_row_copy_at(_row_loop_triton.copy_rows_at)


def project_many(modules, x_list):
    x = take(x_list)
    if (not torch.compiler.is_compiling() and x.is_contiguous()
            and all(can_linear(module, x) for module in modules)):
        outputs = int8_backend.linear_multi(modules, x.reshape(-1, x.shape[-1]))
        return tuple(out.reshape(*x.shape[:-1], out.shape[-1]) for out in outputs)
    return tuple(module(x) for module in modules)


def _bf16_bits_eligible(x, *, approximate=False):
    """A BF16 activation on a CUDA GPU that runs FP16 kernels but is below the BF16 floor (Turing): the bits variants apply."""
    return (_bits_triton is not None and x.dtype == torch.bfloat16
            and cuda_inference(x, capability_floor=(7, 5), approximate=approximate)
            and not device_supported(x.device, torch.bfloat16))


def _consecutive_segments(segments, total):
    """Segments (start, stop, row) that tile the rows in equal spans with rows 0, 1, 2...: one modulation row per batch row or frame."""
    span = segments[0][1] - segments[0][0] if segments else 0
    return (span > 0 and span * len(segments) == total
            and all(start == index * span and stop == start + span and row == index for index, (start, stop, row) in enumerate(segments)))


def norm_modulate(x_list, norm, shift, scale, segments, *, dtype=None):
    """norm(x), cast to dtype when given (an FP32 modulation after a 16-bit norm), then per segment (start, stop, row) of rows
    x * (1 + scale[row]) + shift[row] with PyTorch's roundings in the modulated dtype. norm may be weightless.
    Preserve Precision keeps the native norm and rounds each BF16 operation separately even on packed-FMA devices."""
    x = take(x_list)
    weight = norm.weight
    if (dtype is None and weight is None and getattr(type(norm), "forward", None) is torch.nn.LayerNorm.forward and kernel_policy.allow_approximate()
            and _consecutive_segments(segments, x.shape[0])):
        # Faster approximate kernels allowed: a plain weightless LayerNorm (a subclass with its own forward, e.g. normalizing in another
        # dtype, keeps the exact path) with one modulation row per equal span of rows is one fused AdaLN call on (spans, rows, dim),
        # rounded once (one ulp apart from the exact path on a few elements per million).
        spans, rows = len(segments), segments[0][1] - segments[0][0]
        x_list, x = [x.view(spans, rows, x.shape[-1])], None
        return _layer_norm_modulate(x_list, shift[:spans].to(x_list[0].dtype).unsqueeze(1), scale[:spans].to(x_list[0].dtype).unsqueeze(1), norm.eps).view(spans * rows, -1)
    layout = x.is_contiguous() and (weight is None or weight.device == x.device and weight.dtype == x.dtype) and x.shape[-1] <= 8192
    native = layout and _triton is not None and cuda_inference(x)
    fused = native and (kernel_policy.allow_approximate() or not packed_fma(x.device.index))
    bits = (not native and dtype is None and layout and _bf16_bits_eligible(x)  # bit-identical to the eager path
            and scale.dtype in (torch.float32, torch.bfloat16) and shift.dtype == scale.dtype)
    # Keep FP32 modulation and nonstandard table layouts on the original PyTorch path.
    rounded = (native and not fused and dtype in (None, x.dtype) and x.ndim == 2 and x.size(1) > 0 and scale.shape == shift.shape
               and all(t.ndim == 2 and t.size(1) == x.size(1) and t.stride(1) == 1 and t.device == x.device
                       and t.dtype in (torch.bfloat16, torch.float32) for t in (scale, shift))
               and isinstance(segments, (list, tuple))
               and all(0 <= start <= stop <= x.size(0) and 0 <= row < scale.size(0) for start, stop, row in segments))
    if choose("Segmented Norm Modulation", owned_triton=fused or bits or rounded):
        if bits:
            return _bits_triton.norm_modulate(x, norm, shift, scale, segments)
        return _triton.norm_modulate(x, norm, shift, scale, segments, dtype, rounded=rounded)
    x = norm(x)
    if dtype is not None:
        x = x.to(dtype)
    shift, scale = shift.to(x.dtype), scale.to(x.dtype)
    for start, stop, row in segments:
        x[start:stop].mul_(1.0 + scale[row]).add_(shift[row])
    return x


def _fused_norm(norm, dtype):
    """(weight, eps, layer) of a norm shared.kernels.norm_quant_triton computes (RMSNorm; LayerNorm without bias, weightless or with
    LayerNorm's own forward), None for another."""
    if isinstance(norm, torch.nn.RMSNorm):
        return norm.weight, norm.eps if norm.eps is not None else torch.finfo(dtype).eps, False
    if isinstance(norm, torch.nn.LayerNorm) and norm.bias is None and (norm.weight is None or type(norm).forward is torch.nn.LayerNorm.forward):
        return norm.weight, norm.eps, True
    return None


def norm_modulate_rows(x, norm, shift, scale, segments, shape=None, dtype=None):
    """norm_modulate of rows x (rows, dim), borrowed (cast to dtype when given; shift / scale None: norm(x) alone), as an mmgp
    offload.RowSource of `shape` (x's by default) made by ranges of rows, for inputs only their projections read (an attention that makes
    them again by head group, an FFN chunk by chunk: attention_kit.extreme_low_vram()): never whole beside x, rows as from the whole
    (row-wise operations). Its INT8 / FP8 forms come in one pass from the residual where the norm is one shared.kernels.norm_quant_triton
    computes (RowSource.fill_prepared: the norm and modulation in FP32, rounded once)."""
    def fill(start, stop):
        if scale is None:
            rows = norm(x[start:stop])
        else:
            spans = [(max(first, start) - start, min(last, stop) - start, row) for first, last, row in segments if first < stop and last > start]
            rows = norm_modulate([x[start:stop]], norm, shift, scale, spans)
        return rows if dtype is None else rows.to(dtype)
    source = offload.RowSource(x.shape if shape is None else shape, x.dtype if dtype is None else dtype, x.device, fill)
    fused = _fused_norm(norm, x.dtype) if dtype in (None, x.dtype) else None
    if fused is not None:
        source.fill_prepared, source.fill_prepared_at = row_fills(x, fused[0], fused[1], scale, shift, segments, fused[2])
        if shape is not None and scale is not None and x.dim() == 2 and x.is_contiguous():
            # A factorized projection prepares its own input from the original 16-bit modulation.
            # Only loop ranges wholly inside a single modulation span. Keep norm and rounding unchanged.
            def fill_at(first, step, count):
                from .row_loop_triton import copy_rows_at
                end = first + (x.shape[0] - first - count) // step * step + count
                for start, stop, row in segments:
                    if start <= first and end <= stop:
                        return lambda counter: norm_modulate([copy_rows_at(x, counter, first, step, count)], norm, shift, scale, [(0, count, row)])
            source.fill_at = fill_at
    return source


def row_fills(x, weight, eps, scale, shift, segments, layer=False):
    """shared.kernels.norm_quant_triton.row_fills (a RowSource's fill_prepared and fill_prepared_at) where Triton is installed, else (None, None)."""
    if _triton is None:
        return None, None
    from . import norm_quant_triton
    return norm_quant_triton.row_fills(x, weight, eps, scale, shift, segments, layer)


def rms_norm_(x, eps, weight=None):
    """x normalized in place over its last dimension by its RMS (times weight), in one Triton pass in FP32 rounded once (as precise as
    the norm then the weight in 16 bits, two roundings, or more); None where it cannot run (no Triton, a layout whose rows are not one
    stride apart, D above 16384): the caller keeps its own path."""
    width = x.shape[-1]
    if (_triton is None or not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)) or x.stride(-1) != 1 or width > 16384
            or weight is not None and (weight.device != x.device or weight.numel() != width)):
        return None
    try:
        rows = x.view(-1, width)
    except RuntimeError:
        return None
    if not choose("RMSNorm", owned_triton=True):
        return None
    from . import row_loop_triton
    row_loop_triton.rms_norm_rows_(rows, eps, None if weight is None else weight.contiguous())
    return x


def gather_rms_norm(x, eps, count, index=None, first=0, weight=None, offset=0.0, counter=None, step=0):
    """`count` rows of x (R, D), 16-bit with unit column stride (rows index[first + r], or first + r, + counter[0] * step in a CUDA graph
    loop), RMS-normalized times (weight + offset), in one Triton pass in FP32 rounded once (rms_norm_'s values), a new (count, D); None
    where it cannot run (the caller keeps its own path)."""
    if (_triton is None or not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)) or x.stride(-1) != 1 or x.shape[-1] > 16384
            or weight is not None and weight.device != x.device or not choose("RMSNorm", owned_triton=True)):
        return None
    from . import row_loop_triton
    return row_loop_triton.gather_rms_norm(x, eps, count, index, weight, offset, counter=counter, first=first, step=step)


def gather_rows(x, index, count, counter=None, first=0, step=0):
    """x's rows index[first + r] (+ counter[0] * step) for r < count, exactly, in one Triton pass (a new tensor); None where it cannot run."""
    if _triton is None or not x.is_cuda or x.stride(-1) != 1 or not x.view(x.shape[0], -1).is_contiguous():
        return None
    from . import row_loop_triton
    return row_loop_triton.gather_rows(x, index, count, counter, first, step)


def frame_transform_4x4_(x, matrices, frame_rows):
    """Right-multiply groups of four channels by each frame's matrix, in FP32.

    x is a borrowed (batch, tokens, heads, channels) view, possibly a suffix.
    Keep the per-frame matmul for strict precision and unsupported layouts.
    """
    fast = (_triton is not None and cuda_inference(x, dtypes=(torch.bfloat16, torch.float16), approximate=True)
            and x.ndim == 4 and x.shape[0] == 1 and x.stride(-1) == 1 and x.shape[-1] % 4 == 0
            and x.numel() > 0 and x.shape[1] == len(matrices) * frame_rows
            and matrices.shape[1:] == (4, 4) and matrices.dtype == torch.float32 and matrices.device == x.device)
    if choose("Frame Transform 4x4", owned_triton=fast):
        return _triton.frame_transform_4x4_(x, matrices, frame_rows)
    for frame, matrix in enumerate(matrices):
        part = x[:, frame * frame_rows:(frame + 1) * frame_rows]
        part.copy_((part.float().unflatten(-1, (-1, 4)) @ matrix).flatten(-2))
    return x


def scatter_rows_(x, index, y, add=False, counter=None, first=0, step=0):
    """x's rows index[first + r] (+ counter[0] * step) = the rows of y in x's dtype (add: += in FP32, rounded once, as x[rows].add_(y)), the
    indices distinct, in one Triton pass; None where it cannot run (the caller keeps its own path)."""
    if _triton is None or not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16, torch.float32)) or x.stride(-1) != 1 or y.device != x.device:
        return None
    from . import row_loop_triton
    return row_loop_triton.scatter_rows_(x, index, y, add, counter, first, step)


def rms_norm_modulate_supported(rows, shift=None, scale=None):
    """Whether rms_norm_modulate runs for these rows (R, D) and modulation rows: Triton, a 16-bit CUDA tensor, D at most 16384."""
    return (_triton is not None and cuda_inference(rows, dtypes=(torch.bfloat16, torch.float16)) and rows.stride(-1) == 1 and rows.shape[-1] <= 16384
            and (shift is None or shift.stride(-1) == 1 and scale.stride(-1) == 1 and shift.device == rows.device)
            and bool(choose("RMSNorm + Modulation", owned_triton=True)))


def rms_norm_modulate(rows, eps, count, first=0, shift=None, scale=None, span=0, counter=None, step=0, residual=None):
    """The weightless RMSNorm of `count` rows of rows (R, D) from first (+ counter * step, the counter on the device: a CUDA graph loop's),
    with shift / scale (segments, D) x * (1 + scale[s]) + shift[s] for the segment s = row // span: one Triton pass in FP32, rounded once
    (against FP64 at most the error of rms_norm then the modulation in 16 bits: tests/test_rms_norm_modulate_precision.py), a new tensor
    (count, D). residual (count, D, all rows from 0, modulated): added to it in place in the same pass instead (bit-identical to
    residual.add_ of the new tensor), residual returned. Check rms_norm_modulate_supported first."""
    from . import row_loop_triton
    if residual is not None:
        return row_loop_triton.rms_norm_modulate_add_(rows, eps, shift, scale, span, residual)
    return row_loop_triton.rms_norm_modulate(rows, eps, count, first, shift, scale, span, counter, step)


def rms_norm_rows(x, norm, *, shift=None, scale=None):
    """Weightless RMSNorm of (batch, tokens, channels), optionally modulated by
    equal spans. Return independent rows for attention or a residual MLP.
    The norm supplies its epsilon and the model's ordinary fallback."""
    if norm.weight is not None or norm.eps is None:
        raise ValueError("rms_norm_rows requires a weightless RMSNorm with an explicit epsilon")
    if (shift is None) != (scale is None):
        raise ValueError("Provide both shift and scale, or neither")
    batch, tokens, width = x.shape
    groups = 1 if scale is None else scale.shape[1]
    if not groups:
        raise ValueError("RMSNorm modulation needs at least one group")
    rows, span = x.view(-1, width), tokens // groups
    segments = None
    if scale is not None:
        if (scale.shape != (batch, groups, width) or shift.shape != scale.shape or tokens % groups
                or scale.dtype != x.dtype or shift.dtype != x.dtype):
            raise ValueError("RMSNorm modulation needs equal spans and matching scale, shift and input dtypes")
        shift, scale = shift.reshape(-1, width), scale.reshape(-1, width)
        segments = [(i * span, (i + 1) * span, i) for i in range(batch * groups)]
    fused = rms_norm_modulate_supported(rows, shift, scale)

    def fill(start, stop):
        if fused:
            return rms_norm_modulate(rows, norm.eps, stop - start, start, shift, scale, span)
        if scale is None:
            return norm(rows[start:stop])
        parts = [(max(i * span, start) - start, min((i + 1) * span, stop) - start, i)
                 for i in range(start // span, (stop - 1) // span + 1)]
        return norm_modulate([rows[start:stop]], norm, shift, scale, parts)

    def fill_at(first, step, count):
        return lambda counter: rms_norm_modulate(rows, norm.eps, count, first, shift, scale, span, counter, step)

    source = offload.RowSource(x.shape, x.dtype, x.device, fill, fill_at if fused else None)
    source.fill_prepared, source.fill_prepared_at = row_fills(rows, None, norm.eps, scale, shift, segments)
    return source


def rms_norm_modulate_source(rows, eps, shift, scale, span=0):
    """rms_norm_modulate of all the rows of rows (R, D) as an mmgp offload.RowSource, for an input that only linears read (an attention's projections, an
    FFN): fill makes a range's 16-bit rows (rms_norm_modulate's), and the weight formats that declare it (quant_router.rms_modulate_kinds: WGPKernels' INT8
    and NVFP4) make their prepared inputs from rows in one pass, bit for bit their preparation of those 16-bit rows (fused forms, taken by
    offload.prepare_linear_input / prepare_rows and mlp()). None where no format does or the Triton norm they match is not this GPU's (compute capability
    12, whose packed FMA they follow): keep the modulated tensor."""
    if not (rms_norm_modulate_supported(rows, shift, scale) and rows.dtype == torch.bfloat16 and rows.dim() == 2 and packed_fma(rows.device.index)
            and shift.dtype == torch.float32 and scale.dtype == torch.float32 and shift.dim() == 2 and scale.dim() == 2):
        return None
    kinds = quant_router.rms_modulate_kinds(rows)
    if not kinds:
        return None
    span = span or rows.shape[0]

    def fill(start, stop):
        return rms_norm_modulate(rows, eps, stop - start, start, shift, scale, span)

    def fill_prepared(start, stop, form, want_rows):
        y, prepared = quant_router.rms_modulate_prepare(form, rows[start:stop], eps, scale, shift, span, start, want_rows)
        return y, prepared, None

    def fill_prepared_many(start, stop, forms, want_rows):  # the forms of several linears (input scales) in one pass where their format can
        return [(y, prepared, None) for y, prepared in quant_router.rms_modulate_prepare_many(forms, rows[start:stop], eps, scale, shift, span, start, want_rows)]
    source = offload.RowSource(rows.shape, rows.dtype, rows.device, fill, fill_prepared=fill_prepared, fused_kinds=kinds)
    source.fill_prepared_many = fill_prepared_many
    return source


def mean_square_scale_(rows, squares, eps, weight, *, interleaved_rope=None, match_rms_norm=False):
    """rows.mul_(squares.add(eps).rsqrt_()).mul_(weight) in one pass, bit-identical (an RMSNorm over all heads applied to a group of
    heads from statistics taken beforehand): rows (B, T, C), squares (B, T, 1) FP32 or None to compute them from rows, weight (C,).
    Optional interleaved rotation after rounding the normalized rows to their original dtype.
    For split heads of an rms_norm_ layer, match_rms_norm keeps both products in FP32 on the fused path.
    The PyTorch fallback still rounds twice, like the corresponding unfused norm."""
    if match_rms_norm and (squares is None or interleaved_rope is not None):
        raise ValueError("Matching split RMSNorm requires precomputed statistics and separate RoPE")
    if interleaved_rope is not None:
        rope = interleaved_rope
        if (squares is None and _triton is not None and rows.ndim == 3 and rows.shape[0] == 1 and rows.shape[2] == 1536
                and 16 <= rows.shape[1] and rows.numel() < 2**31 and rows.is_contiguous()
                and weight.shape == rows.shape[2:] and weight.is_contiguous() and weight.device == rows.device
                and rope.shape == (1, rows.shape[1], 1, 64, 2) and rope.dtype == torch.float32 and rope.is_contiguous()
                and rope.device == rows.device and cuda_inference(rows, dtypes=_LORA_DTYPES)
                and choose("Row Mean-Square Scale and Rotary Embedding", owned_triton=True)):
            return _triton.row_mean_square_scale_(rows, eps, weight, rope)
        mean_square_scale_(rows, squares, eps, weight)
        rounded_norm_rope_(rows.unflatten(2, (-1, 2 * rope.size(-2))), rope, interleaved=True)
        return rows
    if squares is None:
        # Whole rows. Keep both roundings of the original path and the order of its FP32 reduction.
        if (_triton is not None and cuda_inference(rows, dtypes=_LORA_DTYPES) and rows.ndim == 3 and rows.is_contiguous()
                and rows.shape[2] in (1536, 3072) and 16 * rows.shape[2] <= rows.numel() < 2**31
                and weight.shape == rows.shape[2:] and weight.is_contiguous() and weight.device == rows.device
                and choose("Row Mean-Square Scale", owned_triton=True)):
            return _triton.row_mean_square_scale_(rows, eps, weight)
        squares = rows.to(dtype=torch.float32, copy=True).square_().mean(dim=-1, keepdim=True)
    if (_triton is not None and cuda_inference(rows, dtypes=_LORA_DTYPES) and rows.ndim == 3 and rows.stride(2) == 1 and squares.dtype == torch.float32
            and squares.shape == (*rows.shape[:2], 1) and weight.shape == rows.shape[2:] and weight.is_contiguous() and choose("Mean-Square Scale", owned_triton=True)):
        return _triton.mean_square_scale_(rows, squares, eps, weight, single_round=match_rms_norm)
    return rows.mul_(squares.add(eps).rsqrt_()).mul_(weight)


def square_div_(x, count):
    """x.square_().div_(count) in one pass, bit-identical: x FP32 and contiguous (per-token mean squares from vector norms)."""
    if _triton is not None and cuda_inference(x, dtypes=(torch.float32,)) and x.is_contiguous() and choose("Square / Divide", owned_triton=True):
        return _triton.square_div_(x, count)
    return x.square_().div_(count)


def scale_shift(x_list, scale, shift=None, *, in_place=True, frames=False, fused_add=False):
    """Native dtype arithmetic; optionally broadcast modulation per frame."""
    x = take(x_list)
    broadcast = frames or (x.ndim == 3 and scale.ndim == 3 and scale.shape[1] in (1, x.shape[1]))
    layout = (broadcast and not fused_add and x.ndim == 3 and scale.ndim == 3 and shift is not None and scale.shape == shift.shape
              and x.is_contiguous() and all(t.dtype == x.dtype and t.device == x.device for t in (scale, shift))
              and scale.stride() == shift.stride() and scale.stride(2) == 1  # rows may be strided views (LTX: unbind of a (B, T, K, D) projection)
              and (scale.is_contiguous() or scale.stride(0) == scale.shape[1] * scale.stride(1))
              and scale.shape[0] == x.shape[0] and scale.shape[-1] == x.shape[-1]
              and scale.shape[1] > 0 and x.shape[1] % scale.shape[1] == 0
              and (scale.shape[1] == x.shape[1] and scale.is_contiguous() or scale.shape[0] * scale.shape[1] <= 65535))
    # Modulation rounds both 1 + scale and the product to BF16, as in the eager expression below.
    fused = layout and _triton is not None and cuda_inference(x)
    bits = layout and not fused and _bf16_bits_eligible(x, approximate=True)  # below the BF16 floor
    if choose("Frame Scale/Shift" if frames else "Scale/Shift", owned_triton=fused or bits):
        return (_bits_triton if bits else _triton).scale_shift(x, scale, shift, in_place)
    shape = x.shape
    if frames and scale.shape[1] != x.shape[1]:
        x = x.reshape(x.shape[0], scale.shape[1], -1, x.shape[-1])
        scale = scale.unsqueeze(2)
        shift = None if shift is None else shift.unsqueeze(2)
    if fused_add:
        return torch.addcmul(shift, 1 + scale, x, out=x if in_place else None).reshape(shape)
    x = x.mul_(1 + scale) if in_place else x * (1 + scale)
    if shift is not None:
        x = x.add_(shift) if in_place else x + shift
    return x.reshape(shape)


def norm_scale_shift(x_list, norm, scale, shift, *, in_place=True, fused_add=False):
    """Keep the supplied norm's reduction/affine contract, then modulate.

    Unlike fused AdaLN this retains the native norm reduction and its rounding.
    Residual inputs may be borrowed by passing [residual]; the norm allocates.
    """
    x = norm(take(x_list))
    x_list, x = [x], None
    return scale_shift(x_list, scale, shift, in_place=in_place, fused_add=fused_add)


def layer_norm_modulate(x_list, shift, scale, eps=1e-6, *, frames=False):
    """layer_norm(x) * (1 + scale) + shift over the last dimension; scale and shift broadcast over x, or, with frames, hold one row per
    group of tokens (batch, groups, dim) for x (batch, tokens, dim) with groups dividing the tokens (a modulation per latent frame)."""
    x = take(x_list)
    shape = x.shape
    if frames and scale.ndim == 3 and x.ndim == 3 and scale.shape[1] not in (1, x.shape[1]):
        groups = scale.shape[1]
        x = x.view(shape[0] * groups, shape[1] // groups, shape[2])
        scale, shift = scale.reshape(-1, 1, shape[2]), shift.reshape(-1, 1, shape[2])
    x_list, x = [x], None
    return _layer_norm_modulate(x_list, shift, scale, eps).view(shape)


def _layer_norm_modulate(x_list, shift, scale, eps):
    x = take(x_list)
    valid = (cuda_inference(x, dtypes=(torch.bfloat16, torch.float16), approximate=True)
             and x.ndim in (2, 3) and x.is_contiguous() and x.numel() > 0 and x.shape[-1] <= 8192
             and all(t.ndim > 0 and t.ndim <= x.ndim and t.dtype == x.dtype and t.device == x.device
                     and t.shape[-1] == x.shape[-1] and t.stride(-1) == 1
                     and all(a == 1 or a == b for a, b in zip(t.shape, x.shape[-t.ndim:])) for t in (shift, scale)))
    family = choose("AdaLN", wgpkernels=valid and native_ops.available(x.device),
                    triton=valid and _adaln_triton is not None)
    if family == "wgpkernels":
        return native_ops.implementation.adaln(x, scale, shift, eps)
    if family == "triton":
        return _adaln_triton.adaln(x, scale, shift, eps)
    x = F.layer_norm(x, (x.shape[-1],), eps=eps)
    # The normalized tensor is fresh: modulate it in place, unless a higher-precision modulation promotes the result.
    x_list, in_place, x = [x], scale.dtype == x.dtype, None
    return scale_shift(x_list, scale, shift, in_place=in_place)


def swiglu(x_list, *, packed=True, in_place=True):
    """Native SiLU rounding, followed by native multiplication, without concat.

    Packed input is gate|value. Separate projections pass [gate, value]; both
    are consumed. No approximate kernel is promoted to a new model contract.
    """
    if packed:
        x = take(x_list)
        if in_place and _lora_triton is not None and x.ndim == 2 and x.stride(1) == 1 and cuda_inference(x, dtypes=_LORA_DTYPES) and choose("SwiGLU", owned_triton=True):
            return _lora_triton.swiglu_(x)
        gate, value = x.chunk(2, -1)
    else:
        gate, value = x_list
        x_list.clear()
    return F.silu(gate, inplace=in_place).mul_(value)


def _swiglu_of_linear(layer, x):
    """silu(gate) * value of layer(x), its LoRA added in the same pass over the rows; None when the layer has no such LoRA."""
    if _lora_triton is None or not cuda_inference(x, dtypes=_LORA_DTYPES) or not choose("LoRA Output", owned_triton=True):
        return None
    split = offload.linear_output_and_lora(layer, x)
    if split is None:
        return None
    out, (y, factor, scale, rank_first) = split
    if _lora_triton.supported(out, y, factor, rank_first):
        return _lora_triton.swiglu_(out, y, factor, scale, rank_first)
    out.addmm_(y, factor if rank_first else factor.T, beta=1, alpha=offload.lora_schedule.scalar(scale))
    return swiglu([out])


LORA_RESIDUAL_FUSION = True  # comparison switch


_lora_residual_kernel = weakref.WeakKeyDictionary()  # layer -> whether its last _lora_linear_residual_ took lora_triton.residual_ (graph loops follow it)


def _lora_linear_residual_(layer, x, residual, scale):
    """residual += scale * layer(x) (scale: None or one value per output) for a layer whose LoRAs add one low-rank product: its
    output pass and the residual update in one pass over the rows, with the roundings of layer(x) followed by add_ / addcmul_.
    False where it does not apply: the caller runs them."""
    if (not LORA_RESIDUAL_FUSION or _lora_triton is None or residual.dtype != x.dtype or residual.ndim != 2 or residual.stride(1) != 1
            or not cuda_inference(x, dtypes=_LORA_DTYPES) or not choose("LoRA Output", owned_triton=True)):
        return False
    split = offload.linear_output_and_lora(layer, x)
    if split is None:
        _lora_residual_kernel[layer] = False
        return False
    out, (y, factor, lora_scale, rank_first) = split
    _lora_residual_kernel[layer] = _lora_triton.supported(out, y, factor, rank_first)
    if _lora_residual_kernel[layer]:
        _lora_triton.residual_(residual, out, y, factor, lora_scale, rank_first, scale)
        return True
    out.addmm_(y, factor if rank_first else factor.T, beta=1, alpha=offload.lora_schedule.scalar(lora_scale))
    residual.add_(out) if scale is None else residual.addcmul_(out, scale)
    return True


def gated_mlp(x_list, gate_proj, up_proj, down_proj, activation):
    """Separate projections with native activation rounding and module hooks.

    Evaluate activation before up_proj so its source and result do not coexist
    with the up projection. All three projections keep their MMGP/LoRA hooks.
    """
    x = take(x_list)
    gate = activation(gate_proj(x))
    gate.mul_(up_proj(x))
    del x
    gate_list, gate = [gate], None
    return linear(down_proj, gate_list)


SWIGLU7_CHUNK_BYTES = 64 << 20  # FP32 rows per pass of swiglu7: its temporaries stay this size whatever the rows (a chunk of an FFN's rows)


def swiglu7(x_list, *, interleaved=True):
    """GPT-OSS style SwiGLU with interleaved columns or contiguous gate | linear halves: gate clamped at 7, linear to +-7,
    gate * sigmoid(1.702 * gate) * (linear + 1), in FP32 and rounded once (MAGI-2), by ranges of rows so that the FP32 temporaries stay
    within SWIGLU7_CHUNK_BYTES (elementwise: the same values whatever the ranges). The input is consumed."""
    x = take(x_list)
    shape, rows = x.shape, x.view(-1, x.shape[-1])
    out = rows.new_empty(rows.shape[0], rows.shape[1] // 2)
    del x
    if _triton is not None and cuda_inference(rows, dtypes=(torch.bfloat16, torch.float16)) and rows.stride(-1) == 1:
        return _triton.swiglu7(rows, out, interleaved=interleaved).view(*shape[:-1], -1)
    step = max(1, SWIGLU7_CHUNK_BYTES // (rows.shape[1] * 4))
    for start in range(0, rows.shape[0], step):
        t = rows[start:start + step].float()
        gate, linear = (t[:, ::2], t[:, 1::2]) if interleaved else t.chunk(2, dim=-1)
        gate.clamp_(max=7.0)
        linear.clamp_(min=-7.0, max=7.0).add_(1)
        out[start:start + step] = torch.mul(gate, 1.702).sigmoid_().mul_(gate).mul_(linear)  # the same products (commuted) in place
        del t, gate, linear
    return out.view(*shape[:-1], -1)


def situ(x_list, *, packed=True):
    """Bounded SiLU gate and saturated value, preserving native rounding.

    Packed input is value|gate; separate projections pass [gate, value].
    """
    if packed:
        value, gate = take(x_list).chunk(2, -1)
    else:
        gate, value = x_list
        x_list.clear()
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(value / 25.0))


def swiglu_linear(layer, x_list, residual=None, residual_scale=None):
    if can_linear(layer, x_list[0]):
        return linear(layer, x_list, input_act="swiglu", residual=residual,
                      residual_scale=residual_scale, out=residual)
    output = layer(swiglu(x_list))
    if residual is not None:
        output.mul_(residual_scale).add_(residual)
    return output


def residual_gate_pair(first, second, residual):
    """Round both gate tables together. Keep the original table indices, including repeated gates."""
    if (first.dtype != residual.dtype and first.ndim == 2 and first.shape == second.shape
            and first.dtype == second.dtype and first.device == second.device == residual.device
            and first.stride(1) == second.stride(1) == 1 and first.numel() and _triton is not None
            and cuda_inference(residual, dtypes=_LORA_DTYPES) and choose("Residual Gate Pair", owned_triton=True)):
        from . import row_loop_triton
        return row_loop_triton.gate_pair(first, second, residual.dtype)
    return first.to(residual.dtype), second.to(residual.dtype)


def gated_residual_(residual, x_list, gate, *, tanh=False, fused=False, segments=None, round_branch=False):
    """residual += gate * x in place, x handed off in x_list; gate broadcastable to x, or with segments [(start, stop, row)] over the
    rows of (batch * tokens) a table of gate rows (rows, dim) applied span by span, without a per-token gate tensor. tanh applies to
    the gate first; fused adds in one rounding (addcmul). With segments, round_branch stores the rounded
    gated branch before adding it, including for callers sampling that branch for a cache signature."""
    x = take(x_list)
    gate = gate.tanh() if tanh else gate
    if segments is not None:
        rows, source = residual.view(-1, residual.shape[-1]), x.view(-1, x.shape[-1])
        if not round_branch and len(segments) > 1 and gate.shape == (len(segments), rows.shape[1]) and _consecutive_segments(segments, rows.shape[0]):
            # One broadcasted addcmul, retaining each frame's own gate and the rounded projection.
            shape = (len(segments), -1, rows.shape[1])
            rows.view(shape).addcmul_(source.view(shape), gate[:, None])
            return residual
        if (_triton is not None and 1 < len(segments) <= 16 and rows.shape == source.shape and rows.numel()
                and gate.ndim == 2 and gate.shape[1] == rows.shape[1] and rows.device == source.device == gate.device
                and rows.dtype == source.dtype == gate.dtype and rows.stride(1) == source.stride(1) == gate.stride(1) == 1
                and segments[0][0] == 0 and segments[-1][1] == len(rows)
                and all(0 <= row < len(gate) and start < stop and (not i or start == segments[i-1][1])
                        for i, (start, stop, row) in enumerate(segments))
                and cuda_inference(rows, dtypes=_LORA_DTYPES) and choose("Segmented Residual", owned_triton=True)):
            from . import row_loop_triton
            row_loop_triton.segmented_residual_(rows, source, gate, segments, round_branch)
            return residual
        for start, stop, row in segments:
            if stop > start:
                if round_branch:
                    rows[start:stop].add_(source[start:stop].mul_(gate[row]))
                else:
                    rows[start:stop].addcmul_(source[start:stop], gate[row])
        return residual
    if fused:
        return residual.addcmul_(x, gate)
    x.mul_(gate)
    return residual.add_(x)


def linear_residual_(layer, x_list, residual, scale=None):
    """residual += scale * layer(x) (scale: None for 1, a number, or one value per output channel), written into residual: the INT8
    backend's residual epilogue (one rounding) where the layer supports it, else the layer's output added in place."""
    x = take(x_list)
    if can_linear(layer, x) and residual.dtype == x.dtype and residual.is_contiguous():
        vector = (torch.full((layer.out_features,), scale, dtype=x.dtype, device=x.device) if isinstance(scale, (int, float)) else
                  None if scale is None else scale.reshape(-1).to(x.dtype))
        return linear(layer, [x], residual=residual, residual_scale=vector, out=residual)
    y = layer(x)
    del x
    if scale is None:
        return residual.add_(y)
    return residual.add_(y, alpha=scale) if isinstance(scale, (int, float)) else residual.addcmul_(y, scale.to(y.dtype))


def column_input(layer, rows, dtype, device, segments=None, residual=None, lora_rows=None):
    """For a layer whose input (rows, in_features) in dtype is computed by ranges of columns (an attention output by groups of
    heads: attention_kit out_proj=) and then read by project(layer, [input], residual, gate, segments): an object that takes each
    range as it is ready (append(x_list)) and keeps it as the layer's weight format reads it, smaller than the 16-bit input (INT8
    layers: half), LoRAs included. The layer's weight format declares it (the column_input of its quantization handler, through
    mmgp.quant_router.column_input); None when the layer cannot read its input that way. lora_rows: see project."""
    return quant_router.column_input(layer, rows, dtype, device, segments, residual, lora_rows)


def _lora_row_spans(total, lora_rows):
    """(first, last, on) over the rows [0, total) of a layer's input: the rows one of the model's own LoRAs applies to (an mmgp
    offload.InternalLoraRows) and the rows before and after them."""
    start, stop = max(0, min(lora_rows.start, total)), max(0, min(lora_rows.stop, total))
    return [(first, last, on) for first, last, on in ((0, start, False), (start, stop, True), (stop, total, False)) if last > first]


def _span_segments(segments, first, last):
    """segments [(start, stop, value)] over the rows, for the rows [first, last) alone."""
    return None if segments is None else [(max(start, first) - first, min(stop, last) - first, value) for start, stop, value in segments if min(stop, last) > max(start, first)]


def _own_lora(lora_rows, *layers):
    """Whether one of the model's own LoRAs changes one of these layers on some rows (lora_rows: None or an mmgp offload.InternalLoraRows)."""
    return lora_rows is not None and lora_rows.stop > lora_rows.start and any(layer is not None and lora_rows.data(layer) is not None for layer in layers)


def _project_ranged(layer, x, residual, gate, segments, lora_rows):
    """project() of a tensor with one of the model's own LoRAs on some of its rows: these rows projected apart with the LoRA on, the
    rows before and after them without it."""
    shape, x = x.shape, x.reshape(-1, x.shape[-1])
    target, parts = None if residual is None else residual.view(-1, residual.shape[-1]), []
    for first, last, on in _lora_row_spans(x.shape[0], lora_rows):
        with lora_rows.on() if on else nullcontext():
            parts.append(project(layer, [x[first:last]], None if target is None else target[first:last], gate, _span_segments(segments, first, last)))
    return residual if residual is not None else torch.cat(parts).view(*shape[:-1], -1)


def project(layer, x_list, residual=None, gate=None, segments=None, lora_rows=None):
    """layer(x), x (..., in_features) handed off in x_list or the layer's column_input(): returned, (..., out_features) ((rows,
    out_features) from a column input); or, with residual (..., out_features), added to it and residual returned: linear_residual_
    with gate as its scale, or with segments [(start, stop, row)] over the rows gated_linear with the gate table. lora_rows: the rows
    of x (flattened) that one of the model's own LoRAs applies to (an mmgp offload.InternalLoraRows; a column_input() was given it)."""
    x = take(x_list)
    if not torch.is_tensor(x):  # a column_input(): its handler's own projection
        return x.linear() if residual is None else x.linear_residual(residual, gate) if segments is None else x.gated_linear(residual, gate, segments)
    if _own_lora(lora_rows, layer):
        return _project_ranged(layer, x, residual, gate, segments, lora_rows)
    if residual is None:
        return layer(x)
    x_list, x = [x.reshape(*residual.shape[:-1], x.shape[-1])], None
    return linear_residual_(layer, x_list, residual, gate) if segments is None else gated_linear(layer, x_list, residual, gate, segments)


SEGMENT_GATED_GEMM = True  # comparison switch: False runs one linear per segment


def _add_scaled_rows_(target, y, scale):
    """addcmul_ with one contiguous gate vector broadcast over consecutive rows."""
    if (_triton is not None and target.ndim == 2 and target.shape == y.shape and scale.shape == target.shape[1:]
            and target.dtype == y.dtype == scale.dtype and target.device == y.device == scale.device
            and target.numel() >= 65536 and target.shape[1] == 1536
            and target.is_contiguous() and y.is_contiguous() and scale.is_contiguous()
            and cuda_inference(target, dtypes=_LORA_DTYPES) and choose("Gated Row Addition", owned_triton=True)):
        from . import row_loop_triton
        row_loop_triton.residual_add_at(target, y, scale, None, 0, 0)
    else:
        target.addcmul_(y, scale)


def gated_linear(layer, x_list, residual, gate, segments):
    """residual[start:stop] += gate[row] * layer(x[start:stop]) for each segment (start, stop, row), written into residual: the INT8
    backend's residual epilogue (one rounding) where the layer supports it, else the layer's output scaled and added in place."""
    x = take(x_list)
    fused = can_linear(layer, x) and residual.dtype == x.dtype and residual.is_contiguous()
    if fused and SEGMENT_GATED_GEMM and segments and x.dim() == 2 and int8_backend.segment_gated_linear_supported(layer, x):  # one GEMM per chunk of rows
        from . import row_loop_triton
        return int8_backend.segment_gated_linear_(layer, x, residual, gate, row_loop_triton.segment_runs(segments))
    for start, stop, row in segments:
        if stop > start:
            target = residual[start:stop]
            if fused:
                out = linear(layer, [x[start:stop]], residual=target, residual_scale=gate[row].to(x.dtype), out=target)
                if out is not target:
                    target.copy_(out)
            else:
                _add_scaled_rows_(target, layer(x[start:stop]), gate[row].to(residual.dtype))
    return residual


MLP_MIN_ROWS = 512  # fewer rows per chunk make the GEMMs less efficient (RTX 4090: 3744 rows within noise, 936 rows 3-5 % slower)
MLP_MIN_CHUNKS = 4  # an FFN with two expanded operands per chunk (gate | up, or activation | prefix) keeps its working set within a quarter of the whole expansion, as the models' former loops did; a single expansion follows the L2 budget alone (Qwen Image: 2304-row chunks, 6 % faster than 1024)
MLP_ROW_MULTIPLE = 256  # chunks of whole GEMM row tiles: 980 rows ran a Flux single block 6 % slower than 768 (a partial last tile)
MLP_MAX_CHUNKS = 16  # per call: every chunk adds its kernels to a block's CUDA graph, where graph loops cannot run its chunks
MLP_MAX_LOOPED_CHUNKS = 64  # where they can (cuda_graphs.loop_available): a 1080p MAGI-2 refiner FFN (517k rows) 693 -> 689 ms, peak 2.22 -> 0.56 GiB
MLP_L2_FRACTION = 0.75  # of the device's L2 cache for a chunk's working set, so that the activation kernel reads it from L2
_l2_cache_bytes = {}


def mlp_cache_rows(tokens, expanded_row_bytes, device, double=False):
    """Cache budget in rows. Deciding whether to stream needs only this limit,
    without asking whether the device can record a WHILE loop."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _l2_cache_bytes:
        _l2_cache_bytes[index] = torch.cuda.get_device_properties(index).L2_cache_size
    budget = int(_l2_cache_bytes[index] * MLP_L2_FRACTION) // expanded_row_bytes
    if double:
        budget = min(budget, -(-tokens // MLP_MIN_CHUNKS))
    return max(MLP_MIN_ROWS, budget // MLP_ROW_MULTIPLE * MLP_ROW_MULTIPLE)


def mlp_chunk_rows(tokens, expanded_row_bytes, device, double=False):
    """Rows per chunk of mlp(): the chunk's working set (expanded_row_bytes per row: the fc1 output, plus the up projection or the
    concatenated fc2 input of a prefix MLP) within MLP_L2_FRACTION of the device's L2 cache, and, for those double working sets,
    within a MLP_MIN_CHUNKS-th of the tokens; never fewer than MLP_MIN_ROWS nor more than MLP_MAX_CHUNKS chunks per call; the whole
    input when it is that short. A larger floor (2048 rows) used to override the budget for wide FFNs and raised their transient above
    the former per-model loops (Flux single blocks: 113 MB against 43 MB at 1024x1024)."""
    budget = mlp_cache_rows(tokens, expanded_row_bytes, device, double)
    max_chunks = MLP_MAX_LOOPED_CHUNKS if cuda_graphs.loop_available(device) else MLP_MAX_CHUNKS
    rows = max(budget, -(-tokens // max_chunks))
    return min(tokens, rows)


MLP_PROBE = True  # comparison switch: False keeps mlp_chunk_rows' size
MLP_PROBED_CHUNKS = 64  # per call with a probed size: a size faster per row may take more chunks than MLP_MAX_CHUNKS
_mlp_probing = False
_probe_times = weakref.WeakKeyDictionary()  # fc2 -> {rows: milliseconds per row}: its FFN's probe curve, which sizes its graph loops' turns (_chunk_ms)


def _probed_chunk_rows(x, out, fc1, fc2, act, up, residual, scale, rows):
    """Rows per chunk of this FFN from the probe of its chunk sizes on this GPU (shared.kernels.chunk_rows: once per FFN and GPU, a
    second or so, on scratch copies of the call's first rows): the size, of at most the rule's `rows` (so never a larger working set),
    that computes the call's rows fastest, in at most MLP_PROBED_CHUNKS chunks. `rows` where nothing faster is known."""
    global _mlp_probing

    def kind(layer):  # what changes the kernels a layer runs
        return f"{getattr(getattr(layer, 'weight_qtype', None), 'name', layer.weight.dtype)}{'+lora' if offload.lora_active(layer) else ''}"

    identity = (f"mlp {act} {fc1.in_features}x{fc1.out_features}x{fc2.out_features} {kind(fc1)} {kind(fc2)}{'' if up is None else ' up ' + kind(up)} "
                f"{str(x.dtype).rsplit('.', 1)[-1]} int8={int8_backend._backend} residual={'none' if residual is None else 'gated' if scale is not None else 'plain'}")

    def prepare(most):
        source = x.fill(0, most) if isinstance(x, offload.RowSource) else x[:most].clone()
        target = None if residual is None else out[:most].clone()

        def launch(count):
            global _mlp_probing
            _mlp_probing = True
            try:
                mlp([source[:count]], fc1, fc2, act, up=up, residual=None if target is None else target[:count], gate=scale)
            finally:
                _mlp_probing = False
        return launch

    total = x.rows() if isinstance(x, offload.RowSource) else x.shape[0]
    times = chunk_rows.curve(identity, x.device, "FFN", prepare, min(rows, total))
    if times is None:
        _probe_times.pop(fc2, None)
        return rows
    _probe_times[fc2] = times
    return chunk_rows.choose(times, total, rows, MLP_PROBED_CHUNKS) or rows


MLP_LOOP_COST = 0.001  # share of a turn's chunks' time its pause may cost (cuda_graphs.loop_turn_size)
MLP_LOOP_CHUNKS_PER_TURN = None  # a fixed number of chunks per turn instead (comparisons, tests)
_LOOP_ACTIVATIONS = {"gelu": lambda h: torch.ops.aten.gelu_(h, approximate="tanh"), "gelu_erf": lambda h: torch.ops.aten.gelu_(h, approximate="none"),
                     "silu": torch.ops.aten.silu_}
mlp_loop_refusals = collections.Counter()  # why mlp() calls recorded in graphs ran without a loop ("looped": those with one)
cuda_graphs.register_key(lambda: (MLP_PROBE, MLP_LOOP_COST, MLP_LOOP_CHUNKS_PER_TURN, SEGMENT_GATED_GEMM))  # cuda_graphs.GRAPH_LOOPS is already in the key
def _chunk_ms(fc2, rows):
    """The time of a chunk of `rows` rows of this FFN: from its probe curve (the time per row of the probed size nearest `rows`), known
    before the block runs, so that its capture waits for nothing; else as timed in its block's eager warmup (the call before its
    capture); None if neither."""
    times = _probe_times.get(fc2)
    if times:
        return times[min(times, key=lambda size: abs(size - rows))] * rows
    return cuda_graphs.loop_turn_ms(fc2, ("mlp chunk", rows))


def _streamed_frame_tail(source, fc1, fc2, act, span, groups, members, size, stride, per_turn, hidden, model_rows):
    """Pair a short remainder with an already looped frame prefix. Preserve the two GEMM sizes,
    reuse the hidden buffer, and leave the timing decision for the long chunk unchanged."""
    tail = span - size
    if (source is None or source.fused_kinds or stride != span or not 0 < tail < size or members[0][0] != 0
            or len(groups) != 2 or act is None):
        return None
    tails = groups.get((tail, None))
    if (tails is None or len(tails) != len(members)
            or any(t[0] != m[1] or t[2] is not m[2] for m, t in zip(members, tails))):
        return None
    supported = getattr(fc1.weight, "frame_mlp_supported", None)
    if supported is None or not supported(fc1, fc2, model_rows, act, tail):
        return None
    fills = [source.fill_at(i * span + size, per_turn * span, tail) for i in range(per_turn)]
    if None in fills:
        return None
    h = hidden[:tail]
    first = int8_backend.row_loop_linear(fc1, model_rows, tail)
    second = int8_backend.row_loop_linear(fc2, h, tail, act=act, out_at=True)
    if first is None or second is None:
        return None

    def run(i, counter, out, gate):
        first(fills[i](counter), h, counter)
        second(h, out, counter, out_at=(i * span + size, per_turn * span), residual=out, residual_scale=gate, scale_span=span)

    return run, tails


def _mlp_graph_loop(x, out, fc1, fc2, act, residual, chunks, segments, up=None, chunk_fn=None, frame_rows=0):
    """While a CUDA graph is captured, runs mlp()'s chunks as graph loops (mmgp.cuda_graphs.loop): the evenly spaced chunks of one size (a
    position inside each frame when frames are cut in chunks of two sizes) take one loop, one turn of MLP_LOOP_CHUNKS_PER_TURN chunks recorded
    once instead of the nodes of every chunk. Two routes, both with the usual path's chunks, kernels and order of operations (the same bits):
    - kernels: the INT8 kernels find their rows through the loop's counter (ConvRot and Quanto INT8 linears on WGPKernels with row-offset
      entry points or on the Triton backend, LoRAs through their counter forms), an activation in place, one fc2 fuses into its quantizer
      (packed SwiGLU, WGPKernels) or a SwiGLU of a separate up projection: no copies (the Triton backend adds fc2's output to the
      residual rows by the counter, as the usual path's own addition);
    - generic (any other weight format and backend: Kitchen, FP8, 16-bit, GGUF): the turn's input rows, residual rows and segment
      gate gathered at fixed addresses (row_loop_triton), mlp()'s own chunk (chunk_fn) run on them, the output rows stored back: three
      copies of a chunk's rows; it needs the loop's allocations in the graph's pool (cuda_graphs.loop_allocations).
    One gate, a table for equal spans, or separate groups of chunks sharing a gate in an irregular layout.
    x may be an offload.RowSource with fill_at, whose rows each turn then makes in
    the loop's body. Returns the chunks left for the usual path."""
    source = None if isinstance(x, torch.Tensor) else x
    sample = lambda rows, width: torch.empty((rows, width), dtype=x.dtype, device=x.device)  # shapes for the kernels' choices (no kernel runs)
    refusal = "no loops" if not cuda_graphs.loop_available(x.device) else "gate without residual" if residual is None and segments[0][2] is not None else None
    span, gate = 0, segments[0][2]
    grouped = chunks[0][2] is not None and chunks[0][2].ndim == 2
    irregular = False
    if refusal is None and len(segments) > 1:  # a gate per segment: the kernels read the vector of their rows' segment
        span = segments[0][1] - segments[0][0]
        if any(start != index * span or stop != start + span for index, (start, stop, _) in enumerate(segments)):
            if grouped:
                refusal = "uneven grouped segments"
            irregular, span = True, 0
    if refusal:
        mlp_loop_refusals[refusal] += 1
        return chunks
    from . import row_loop_triton
    generic = chunk_fn is not None and cuda_graphs.loop_allocations()
    fusable = act if up is None and act in ("gelu", "swiglu") else None
    fused = fusable if fusable and can_linear(fc2, sample(1, fc1.out_features), act=fusable) else None  # the usual path's choice
    lora1, lora2, lora_up = offload.lora_active(fc1), offload.lora_active(fc2), up is not None and offload.lora_active(up)
    kernel_refusal = ("multiple gates per chunk" if grouped and not frame_rows
                      else "SwiGLU of fc1's LoRA pass" if fusable == "swiglu" and fused is None
                      else "activation" if fused is None and act not in _LOOP_ACTIVATIONS and not (act == "swiglu" and up is not None)
                      else "LoRA without graph pool" if (lora1 or lora2 or lora_up) and not cuda_graphs.loop_allocations()
                      else "LoRA output" if lora2 and (residual is None or not _lora_residual_kernel.get(fc2, False)) else None)
    if kernel_refusal and not generic:
        mlp_loop_refusals[kernel_refusal] += 1
        return chunks
    left, groups = [], {}
    for chunk in chunks:
        # Chunks of one uneven segment borrow the same scale object. A loop over them
        # needs no token-to-gate map and keeps its absolute input and output offsets.
        groups.setdefault((chunk[1] - chunk[0], id(chunk[2]) if irregular else None), []).append(chunk)
    counter, activation = None, None if fused is not None or up is not None or act not in _LOOP_ACTIVATIONS else _LOOP_ACTIVATIONS[act]
    paired = None
    for (size, _), members in groups.items():
        if members is paired:
            continue
        if irregular:
            gate = members[0][2]
        stride = members[1][0] - members[0][0] if len(members) > 1 else 0
        if len(members) < 2 or any(first != members[0][0] + index * stride for index, (first, *_) in enumerate(members)):
            left += members
            continue
        per_turn = (min(MLP_LOOP_CHUNKS_PER_TURN, len(members)) if MLP_LOOP_CHUNKS_PER_TURN
                    else cuda_graphs.loop_turn_size(x.device, _chunk_ms(fc2, size), len(members), MLP_LOOP_COST))
        turns = len(members) // per_turn
        if turns == 1:  # chunks too short for their pauses: one turn would hold them all, as many nodes as without a loop
            mlp_loop_refusals["short chunks"] += 1
            left += members
            continue
        base, step = members[0][0], per_turn * stride
        fills = None if source is None else [source.fill_at(base + index * stride, step, size) for index in range(per_turn)]
        if fills is not None and None in fills:
            mlp_loop_refusals["row source fill"] += 1
            left += members
            continue
        linears = None
        if kernel_refusal is None:
            h, value = sample(size, fc1.out_features), None if up is None else sample(size, up.out_features)
            # a linear with LoRAs runs as in the usual path (module hooks, cuBLAS) on rows at fixed addresses made in the body: fc1 (and up)
            # on the turn's rows gathered or filled there, fc2 on h, its LoRA output and residual update by the counter form of lora_triton.residual_
            x_rows = sample(size, fc1.in_features) if source is not None else x
            first_linear = None if lora1 else int8_backend.row_loop_linear(fc1, x_rows, size)
            up_linear = None if up is None or lora_up else int8_backend.row_loop_linear(up, x_rows, size)
            second_linear = None if lora2 else int8_backend.row_loop_linear(fc2, h, size, act=fused, out_at=True)
            if not (first_linear is None and not lora1 or second_linear is None and not lora2 or up is not None and up_linear is None and not lora_up):
                linears = first_linear, up_linear, second_linear
        if linears is None and not generic:
            mlp_loop_refusals["linears"] += 1
            left += members  # the groups looped already stay looped
            continue
        tail = None
        if (source is not None and linears is not None and residual is not None and not (lora1 or lora2 or grouped)
                and len(members) == len(segments) and up is None and span):
            pair = _streamed_frame_tail(source, fc1, fc2, fused, span, groups, members, size, stride, per_turn, h, out)
            if pair is not None:
                tail, paired = pair
                left += paired[turns * per_turn:]
        if counter is None:
            if span:  # Regular spans need a table only if at least one group actually loops.
                gate = torch.stack([scale for *_, scale in segments])
            counter = torch.empty(1, dtype=torch.int64, device=x.device)

        def project(linear, module, lora, rows, target):  # module(the turn's rows): rows gathered or filled at fixed addresses, else by the counter
            if lora:
                return module(rows)
            linear(x, target, counter, x_at=(first, step)) if rows is None else linear(rows, target, counter)
            return target
        with cuda_graphs.loop(turns, counter):
            for index in range(per_turn):
                first = base + index * stride
                rows = None
                if linears is None:  # generic: mlp()'s own chunk on the turn's rows gathered at fixed addresses, its output rows stored back
                    rows = fills[index](counter) if source is not None else row_loop_triton.copy_rows_at(x, counter, first, step, size)
                    target = rows if residual is None else row_loop_triton.copy_rows_at(out, counter, first, step, size)  # out is x without residual
                    if grouped:  # whole frames per chunk, including a distinct gate for every frame
                        scale = row_loop_triton.copy_rows_at(gate, counter, first // span, step // span, size // span)
                    else:
                        scale = gate if not span else row_loop_triton.segment_row_at(gate, counter, first, step, span)
                    chunk_fn(rows, target, scale)
                    row_loop_triton.store_rows_at(out, target, counter, first, step)
                    rows = target = scale = None
                    continue
                first_linear, up_linear, second_linear = linears
                if source is not None or lora1 or lora_up:  # the turn's input rows, made in the body (from the graph's pool)
                    rows = fills[index](counter) if source is not None else row_loop_triton.copy_rows_at(x, counter, first, step, size)
                h = project(first_linear, fc1, lora1, rows, h)
                if up is not None:  # silu(gate) * value in place on h, as the usual path
                    h = swiglu([h, project(up_linear, up, lora_up, rows, value)], packed=False)
                elif activation is not None:
                    activation(h)
                rows = None
                if lora2:
                    base_out, (y, factor, lora_scale, rank_first) = offload.linear_output_and_lora(fc2, h)
                    row_loop_triton.lora_residual_at(out, base_out, y, factor, lora_scale, rank_first, gate, counter, first, step, span)
                    del base_out, y
                else:
                    second_linear(h, out, counter, out_at=(first, step), residual=residual, residual_scale=gate, scale_span=span)
                if tail is not None:
                    tail(index, counter, out, gate)
        mlp_loop_refusals["looped"] += 1
        mlp_loop_refusals["generic route" if linears is None else "kernel route"] += 1
        mlp_loop_refusals[f"{per_turn} per turn ({_chunk_ms(fc2, size) or 0:.2f} ms chunks)"] += 1
        left += members[turns * per_turn:]
    return chunks if counter is None else left


def gate_segments(gate, batch, tokens):
    """mlp() segments for a gate of shape (batch or 1, groups, dim) over an input (batch, tokens, dim): groups is 1, or a number of
    frames that divides the tokens. A gate per token does not fit segments: apply it after mlp()."""
    gate = gate.reshape(gate.shape[0], -1, gate.shape[-1])
    groups, span = gate.shape[1], tokens // gate.shape[1]
    return [(b * tokens + g * span, b * tokens + (g + 1) * span, gate[b if gate.shape[0] > 1 else 0, g]) for b in range(batch) for g in range(groups)]


def frame_mlp(x_list, fc1, fc2, act, residual, gate, *, frames=None):
    """FFN with one gate per equal-length frame group. Only combine groups when both projections
    allow it. Other kernels can select a different accumulation or fused residual for a different row count."""
    batch, tokens, dim = residual.shape
    groups = gate.shape[1] if frames is None else frames
    # A handler that preserves both per-frame projection paths and consumes the gates inside fc2
    # can combine whole frames even under Preserve Precision. A streamed input
    # still fills only the chunk being projected, never the entire activation.
    supported = getattr(fc1.weight, "frame_mlp_supported", None)
    if frames is not None and groups > 1 and supported is not None and tokens % groups == 0:
        span = tokens // groups
        x = x_list[0]
        # The handler checks device, dtype and width. For a row source those
        # come from the matching residual, without generating a sample row.
        streamed = (isinstance(x, offload.RowSource) and x.shape == residual.shape and x.device == residual.device
                    and x.fill_at is not None and not x.fused_kinds)
        if ((isinstance(x, torch.Tensor) or streamed) and x.dtype == residual.dtype and residual.is_contiguous()
                and gate.shape[1] in (1, groups) and gate.shape[-1] == dim
                and supported(fc1, fc2, residual if streamed else x, act, span)
                and 2 * span <= mlp_chunk_rows(batch * tokens, fc1.out_features * x.dtype.itemsize, x.device)):
            if batch > 1 and gate.shape[1] == 1:
                gate = gate.expand(-1, groups, -1)
            del x
            return mlp(x_list, fc1, fc2, act, residual=residual, segments=gate_segments(gate, batch, tokens), frame_rows=span)
        del x
    # A compressed gate need not change projection shapes. Let both weight handlers opt
    # into the larger GEMM, otherwise broadcast the gate over the original frame spans.
    def permits(layer):
        weight = layer.weight
        allowed = getattr(weight, "batch_mlp_segments", False)
        if frames is not None:
            allowed = kernel_policy.allow_approximate() and allowed
        return allowed and not offload.lora_active(layer)

    if groups > 1 and permits(fc1) and permits(fc2):
        if gate.shape[1] == 1:
            return mlp(x_list, fc1, fc2, act, residual=residual, segments=gate_segments(gate, batch, tokens))
        shape = (batch, groups, tokens // groups, dim)
        out = [mlp(x_list, fc1, fc2, act).view(shape)]
        return gated_residual_(residual.view(shape), out, gate.unsqueeze(2), fused=True).view_as(residual)
    if gate.shape[1] == 1 and groups > 1:
        gate = gate.expand(-1, groups, -1)
    return mlp(x_list, fc1, fc2, act, residual=residual, segments=gate_segments(gate, batch, tokens))


def _mlp_ranged(x_list, fc1, fc2, act, up, prefix, residual, gate, segments, lora_rows, row_multiple):
    """mlp() with one of the model's own LoRAs on some rows: these rows through the FFN apart with the LoRA on, the rows before and
    after them without it, each range by its own chunks."""
    x = take(x_list)
    source = x if isinstance(x, offload.RowSource) else None
    shape, dim = x.shape, x.shape[-1]
    total = source.rows() if source is not None else x.numel() // dim
    if source is None:
        x = x.view(-1, dim)
    target = None if residual is None else residual.view(-1, dim)
    prefix = None if prefix is None else prefix.view(-1, prefix.shape[-1])
    for first, last, on in _lora_row_spans(total, lora_rows):
        # a range of an input given by ranges of rows: its rows, in a CUDA graph loop as well where the input can
        rows = x[first:last] if source is None else offload.RowSource((last - first, dim), source.dtype, source.device, lambda start, stop, first=first: source.fill(first + start, first + stop),
                                                                       None if source.fill_at is None else lambda start, step, count, first=first: source.fill_at(first + start, step, count))
        with lora_rows.on() if on else nullcontext():
            mlp([rows], fc1, fc2, act, up=up, prefix=None if prefix is None else prefix[first:last], residual=None if target is None else target[first:last],
                gate=gate, segments=_span_segments(segments, first, last), row_multiple=row_multiple)
    return (x if target is None else target).view(shape)


def mlp(x_list, fc1, fc2, act, *, up=None, prefix=None, residual=None, gate=None, segments=None, lora_rows=None, row_multiple=1, frame_rows=0):
    """fc2(act(fc1(x))) by chunks of tokens (mlp_chunk_rows): each chunk's output replaces its input rows, or is added to residual
    scaled by gate and written into residual. x, handed off in x_list, and residual have shape (..., dim) and are contiguous.
    act: 'gelu' (tanh approximation), 'gelu_erf', 'silu', 'situ' (fc1 rows value | gate), 'swiglu' (fc1 rows gate | value), or
    'swiglu7' (fc1 rows interleaved gate / linear, GPT-OSS clamps) or 'swiglu7_split' (gate | linear).
    With up, fc1 is the gate and up is the value projection for situ/swiglu. prefix: rows
    (..., p) borrowed and concatenated before the activated fc1 output as fc2's input (fc2 reads p + the activation's width: the
    single-stream blocks of Flux, whose second linear takes the attention output and the MLP together). gate is one vector per channel
    for all tokens, or segments [(start, stop, vector)] over the flattened tokens (frames, spans, batch rows: gate_segments). Where
    the INT8 backend supports it, the activation is fused into fc2's kernel (gelu, packed swiglu, without prefix) and the gated residual
    into its epilogue, rounded once; otherwise the activation runs in place and the residual update follows. Returns x, or residual.
    x may be an mmgp offload.RowSource: each chunk of rows is made (its fill) just before fc1 reads it, so that the input is never whole (a
    normalized and modulated copy of the residual: a chunk reads its own rows before its output is added; without residual the output is a new
    tensor), or prepared for fc1 in one pass where the source makes fc1's format's form (its fused kinds: rms_norm_modulate_source).
    row_multiple rounds the chunk size up to whole groups within each segment when smaller GEMMs change projection rounding.
    frame_rows combines whole segments within the chunk budget for handlers with a per-frame gated output epilogue.
    lora_rows: the rows (flattened tokens) that one of the model's own LoRAs applies to (an mmgp offload.InternalLoraRows)."""
    if _own_lora(lora_rows, fc1, fc2, up):
        return _mlp_ranged(x_list, fc1, fc2, act, up, prefix, residual, gate, segments, lora_rows, row_multiple)
    x = take(x_list)
    source = x if isinstance(x, offload.RowSource) else None
    shape, dim = x.shape, x.shape[-1]
    total = source.rows() if source is not None else x.numel() // dim
    if source is None:
        x = x.view(-1, dim)
    out = (x if source is None else torch.empty((total, dim), dtype=source.dtype, device=source.device)) if residual is None else residual.view(-1, dim)
    chunk_of = source.fill if source is not None else lambda first, last: x[first:last]
    if source is not None and source.fused_kinds and up is None and prefix is None and not offload.lora_active(fc1):  # fc1's input prepared in one pass
        chunk_of = lambda first, last: offload.fused_rows_input(source, (fc1,), first, last) or source.fill(first, last)
    prefix = None if prefix is None else prefix.view(-1, prefix.shape[-1])
    # working set per row: the fc1 (and up) output, plus the concatenated fc2 input that coexists with it for a prefix MLP
    width = fc1.out_features + (0 if up is None else up.out_features) + (0 if prefix is None else prefix.shape[-1] + fc1.out_features)
    rows = total if _mlp_probing else mlp_chunk_rows(total, width * x.dtype.itemsize, x.device, double=up is not None or prefix is not None)
    partition_key = None
    if (not frame_rows and MLP_PROBE and not _mlp_probing and row_multiple == 1 and up is None and prefix is None
            and (source is None or not source.fused_kinds) and cuda_inference(out, dtypes=_LORA_DTYPES)):
        partition_key = chunk_rows.partition_identity(x, fc1, fc2, total, rows, segments, residual, MLP_MAX_CHUNKS)
    if frame_rows:
        rows = rows // frame_rows * frame_rows
    elif row_multiple > 1:
        rows = min(total, -(-rows // row_multiple) * row_multiple)
    elif (partition_key is None and MLP_PROBE and not _mlp_probing and prefix is None and rows < total
            and cuda_inference(out if source is not None else x, dtypes=_LORA_DTYPES)):
        # a chunk size that this GPU computes faster per row than the rule's, when its probe knows one
        rows = _probed_chunk_rows(x, out, fc1, fc2, act, up, residual, gate if segments is None else segments[0][2], rows)
    fusable = act if up is None and prefix is None and act in ("gelu", "swiglu") else None
    segments = [(start, stop, None if scale is None else scale.reshape(-1).to(out.dtype)) for start, stop, scale in ([(0, total, gate)] if segments is None else segments)]

    def chunk(rows_in, target, scale, prefix_rows=None):
        """One chunk: rows_in (the chunk's input rows) through the FFN into target (its output rows: residual rows updated, else written),
        gated by scale. CUDA graph loops run it on rows at fixed addresses (_mlp_graph_loop's generic route): the same calls."""
        # an activation that fc2's kernel cannot take (fc2 has a LoRA, whose product needs it) can still share fc1's pass over its rows
        prepared = isinstance(rows_in, offload.LinearInput)  # fc1's input made in its prepared form (a fused row source)
        h = _swiglu_of_linear(fc1, rows_in) if not prepared and fusable == "swiglu" and not can_linear(fc2, rows_in, act=fusable) else None
        activated = h is not None
        h = h if activated else offload.linear_rows(fc1, rows_in, 0, fc1.out_features) if prepared else fc1(rows_in)
        fused = fusable if not activated and fusable and can_linear(fc2, h, act=fusable) else None
        if fused is None and not activated:
            h = (situ([h, up(rows_in)], packed=False) if act == "situ" and up is not None else situ([h]) if act == "situ"
                 else swiglu7([h], interleaved=act == "swiglu7") if act in ("swiglu7", "swiglu7_split")
                 else swiglu([h, up(rows_in)], packed=False) if up is not None else swiglu([h]) if act == "swiglu"
                 else torch.ops.aten.silu_(h) if act == "silu" else torch.ops.aten.gelu_(h, approximate="tanh" if act == "gelu" else "none"))
        rows_in = None
        if prefix_rows is not None:
            h = torch.cat((prefix_rows, h), dim=-1)
        if target.dtype == h.dtype and (fused is not None or (residual is not None and can_linear(fc2, h))):
            linear(fc2, [h], input_act=fused, residual=None if residual is None else target, residual_scale=scale, out=target)
            return
        if fused is None and residual is not None and _lora_linear_residual_(fc2, h, target, scale):
            return  # fc2's LoRA output and the residual update share one pass
        y = linear(fc2, [h], input_act=fused) if fused is not None else fc2(h)
        del h
        if residual is None:
            target.copy_(y)
        elif scale is None:
            target.add_(y)
        elif scale.ndim == 2:
            # One gate per frame, even when both projections run on several frames together.
            target.view(len(scale), -1, dim).addcmul_(y.view(len(scale), -1, dim), scale[:, None, :])
        else:
            _add_scaled_rows_(target, y, scale)

    with int8_backend.chunked_rows(frame_rows):  # the chunks are sized here: the INT8 kernels take each one whole
        if frame_rows:
            chunks = chunk_rows.partitions(segments, rows)
        elif partition_key is not None:
            rows = chunk_rows.partition(partition_key, x, out, width, act, rows, segments, chunk, residual is not None, MLP_MAX_CHUNKS)
            _probe_times.pop(fc2, None)
            chunks = chunk_rows.partitions(segments, rows)
        else:
            chunks = [(first, min(first + rows, stop), scale) for start, stop, scale in segments for first in range(start, stop, rows)]
        loops = len(chunks) > 1 and not _mlp_probing and cuda_graphs.recording() and cuda_graphs.loop_available(out.device)
        if loops and torch.cuda.is_current_stream_capturing():
            refusal = ("row source" if source is not None and (source.fill_at is None or not cuda_graphs.loop_allocations()) else "prefix" if prefix is not None
                       else "up projection" if up is not None and act not in ("swiglu", "situ") else None)
            if refusal:
                mlp_loop_refusals[refusal] += 1
            else:
                chunks = _mlp_graph_loop(source if source is not None else x, out, fc1, fc2, act, residual, chunks, segments, up, chunk, frame_rows)
        # the eager warmup: every chunk timed (the shortest of a size is kept), unless the FFN's probe gives its chunks' time (_chunk_ms)
        timed = loops and not torch.cuda.is_current_stream_capturing() and not _probe_times.get(fc2)
        for first, last, scale in chunks:
            end = cuda_graphs.loop_turn_begin(fc2, ("mlp chunk", last - first)) if timed else None
            chunk(chunk_of(first, last), out[first:last], scale, None if prefix is None else prefix[first:last])
            if end is not None:
                end()
    return out.view(shape)


def _rope_dictionary(positions, width, capacity, grid):
    """Sort each axis of a Cartesian grid only once. Rows outside the grid may be arbitrary."""
    if grid is None:
        coordinates = positions
    else:
        start, frames, height, cols = grid
        stop = start + frames * height * cols
        target = positions[start:stop].view(frames, height, cols, 3)
        coordinates = torch.cat((positions[:start].flatten(), target[:, 0, 0, 0], target[0, :, 0, 1],
                                 target[0, 0, :, 2], positions[stop:].flatten()))
    values, inverse = torch.unique(coordinates.float(), sorted=True, return_inverse=True)
    if len(values) > capacity:
        return None
    indices = inverse.to(torch.int32).mul_(width)
    if grid is None:
        return values, indices.contiguous()
    before, t, y, x, after = indices.split((start * 3, frames, height, cols, (len(positions) - stop) * 3))
    offsets = indices.new_empty(positions.shape)
    offsets[:start].copy_(before.view(-1, 3))
    rows = offsets[start:stop].view(frames, height, cols, 3)
    rows[..., 0].copy_(t[:, None, None])
    rows[..., 1].copy_(y[:, None])
    rows[..., 2].copy_(x)
    offsets[stop:].copy_(after.view(-1, 3))
    return values, offsets


def indexed_split_half_rope(positions, inv_freq, dtype, device, attention, *, grid=None):
    """Three CPU coordinates per token with the same frequency vector. The dictionary and offsets
    are ordinary graph inputs. Keep the dictionary shape independent of coordinate values.
    grid=(start, frames, height, width) declares a Cartesian span in time, row, column order."""
    from shared.attention import supports_indexed_rope
    if (not supports_indexed_rope(attention) or dtype != torch.bfloat16 or _triton is None
            or not device_supported(device, dtype) or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or positions.device.type != "cpu" or positions.ndim != 2 or positions.shape[1] != 3
            or choose(owned_triton=True, kitchen=_kitchen_rms_rope is not None) not in ("wgpkernels", "triton")):
        return None
    width = inv_freq.numel()
    capacity = max(256, (len(positions) + 15) // 16)
    if capacity >= len(positions) or width == 0:
        return None
    packed = _rope_dictionary(positions, width, capacity, grid)
    if packed is None:
        return None
    values, offsets = packed
    # Compute the same products and trig functions as the expanded table on the CPU.
    angles = F.pad(values, (0, capacity - len(values)))[:, None] * inv_freq.detach().cpu().view(1, width)
    table = torch.stack((angles.cos(), angles.sin()), dim=-1).to(dtype)
    return table.to(device), offsets.to(device)


def is_indexed_rope(rope):
    return isinstance(rope, tuple) and torch.is_tensor(rope[1]) and rope[1].ndim == 2


def prepare_split_half_rope(rope):
    if is_indexed_rope(rope):
        return rope
    if not cuda_inference(rope) or choose("Split-Half RMSNorm + RoPE", owned_triton=_triton is not None, kitchen=_kitchen_rms_rope is not None) != "kitchen":
        return rope
    c, s = rope[..., 0], rope[..., 1]
    return rope, torch.stack((c, -s, s, c), dim=-1).reshape(*c.shape, 2, 2)


def can_split_half_rms_rope(x, packed, q_norm, k_norm):
    return ((cuda_inference(x) and (packed is not None or _triton is not None) or _bf16_bits_eligible(x))
            and all(p.device == x.device and p.dtype == x.dtype for p in (q_norm.weight, k_norm.weight)))


def _native_split_half_norm_rope_(tensors, rope):
    if is_indexed_rope(rope):
        table, offsets = rope
        rope = table[(offsets // table.shape[1]).long()].reshape(1, len(offsets), 1, -1, 2)
    for tensor, norm in tensors:
        rows = max(1, (256 << 20) // (tensor[0, 0].numel() * tensor.element_size()))
        for start in range(0, tensor.shape[1], rows):
            part = tensor[:, start:start + rows]
            if isinstance(norm, tuple):
                weight, eps = norm
                part.copy_(F.rms_norm(part, (part.size(-1),), weight, eps))
            else:
                part.copy_(norm(part))
    if rope is not None:
        pairs = rope.shape[-2]
        cosine, sine = rope[..., 0], rope[..., 1]
        scratch = None
        for tensor, _ in tensors:
            first, second = tensor[..., :pairs], tensor[..., pairs:2 * pairs]
            if scratch is None or scratch.shape != first.shape:  # q and k differ in heads under grouped-query attention
                scratch = torch.empty_like(first)
            scratch.copy_(first)
            first.mul_(cosine).addcmul_(second, sine, value=-1)
            second.mul_(cosine).addcmul_(scratch, sine)


def split_half_norm_rope_(q, k, rope, packed, q_norm, k_norm, *, allow_fusion=True):
    x = q if q is not None else k
    if rope is not None and allow_fusion and can_split_half_rms_rope(x, packed, q_norm, k_norm):
        return split_half_rms_rope_(q, k, rope, packed, q_norm, k_norm)
    _native_split_half_norm_rope_([(x, norm) for x, norm in ((q, q_norm), (k, k_norm)) if x is not None], rope)
    return q, k


def norm_rope_once_(x, weight, eps, rope):
    """In place on x (batch, tokens, heads, head_dim), 16-bit with contiguous channels: per-head RMSNorm times weight (head_dim,), then the
    split-half rotation of its first 2 * pairs channels by rope (1 | batch, tokens, 1, pairs, 2) cos / sin, in FP32 rounded once (the
    norm output not rounded before the rotation). One Triton pass; None where it cannot run (the caller keeps its own path)."""
    if (_triton is None or not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)) or x.stride(-1) != 1 or weight.device != x.device
            or not choose("RMSNorm + RoPE", owned_triton=True)):
        return None
    return _triton.rms_rope_(x, weight, rope, eps, round_norm=False)


def interleaved_norm_rope_(q, k, rope, q_norm, k_norm, *, rope_first=False):
    """In place per-head RMSNorm then the rotation of channel pairs (2p, 2p + 1) of q and / or k (batch, tokens, heads, head_dim; the
    other None) by rope (1 | batch, tokens, 1, pairs, 2) cos / sin, a complex frequency table viewed as real; rope None normalizes
    only. Norms: modules with .weight and .eps, or (weight, eps) tuples whose weight is (head_dim,) or one row per head (heads,
    head_dim), in the activation dtype or FP32; with tuples, rope may hold one table per head (1 | batch, tokens, heads, pairs, 2). The
    fused Triton kernel on CUDA inference tensors (FP32 statistics, the norm output rounded to the activation dtype, the rotation in
    FP32 with one rounding), else the norm and paired_rope_ by chunks of tokens, without complex arithmetic. rope_first (tuples): the
    rotation, then the RMSNorm of the rotated rows, both in FP32 and rounded once (Hi3D's and TripoSplat's order)."""
    for x, norm in ((q, q_norm), (k, k_norm)):
        if x is None:
            continue
        if isinstance(norm, tuple):
            weight, eps = norm
            if _triton is not None and cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)) and weight.device == x.device:
                _triton.rms_rope_(x, weight, rope, eps, interleaved=True, rope_first=rope_first)
                continue
            rows = max(1, (64 << 20) // (x[0, 0].numel() * 4))
            for start in range(0, x.shape[1], rows):
                part = x[:, start:start + rows]
                y = part.float()
                if rope_first and rope is not None:
                    y = paired_rope_(y, rope[:, start:start + rows, ..., 0], rope[:, start:start + rows, ..., 1], interleaved=True)
                y = y.mul_(y.square().mean(-1, keepdim=True).add_(eps).rsqrt_()).mul_(weight)
                if not rope_first and rope is not None:  # the norm output rounded, then rotated in FP32
                    y = paired_rope_(y.to(x.dtype).float(), rope[:, start:start + rows, ..., 0], rope[:, start:start + rows, ..., 1], interleaved=True)
                part.copy_(y)
            continue
        if rope is not None and _triton is not None and cuda_inference(x) and norm.weight.device == x.device and norm.weight.dtype == x.dtype:
            _triton.rms_rope_(x, norm.weight, rope, norm.eps, interleaved=True)
            continue
        rows = max(1, (256 << 20) // (x[0, 0].numel() * x.element_size()))
        for start in range(0, x.shape[1], rows):
            part = x[:, start:start + rows]
            normalized = norm(part).to(x.dtype)
            part.copy_(normalized if rope is None else paired_rope_(normalized, rope[:, start:start + rows, ..., 0], rope[:, start:start + rows, ..., 1], interleaved=True))
    return q, k


def split_half_rms_rope_(q, k, rope, packed, q_norm, k_norm):
    """Borrow Q/K destinations. Either can be absent for staged attention."""
    if packed is not None and q is not None and k is not None:
        return _kitchen_rms_rope(q, k, packed, q_norm.weight, k_norm.weight,
                                 epsilon=q_norm.eps, rot_dim=packed.shape[-3] * 2)
    for x, norm in ((q, q_norm), (k, k_norm)):
        if x is None:
            continue
        if packed is not None and x.shape[2] > 1:
            half = x.shape[2] // 2
            _kitchen_rms_rope(x[:, :, :half], x[:, :, half:], packed, norm.weight, norm.weight,
                               epsilon=norm.eps, rot_dim=packed.shape[-3] * 2)
        elif _bf16_bits_eligible(x):  # below the BF16 floor: the kernel reading BF16 as bits
            _bits_triton.rms_rope_(x, norm.weight, rope, norm.eps)
        elif _triton is not None:
            _triton.rms_rope_(x, norm.weight, rope, norm.eps)
        else:
            # A one-head group cannot be divided for Kitchen's paired API.
            _native_split_half_norm_rope_([(x, norm)], rope)
    return q, k


def _norm_parameters(norm, tokens, device):
    """(weight, eps, weight_rows) of a per-head RMSNorm given as a module (.weight, .eps), as a (weight, eps) tuple, or as segments
    [(start, stop, module or tuple)] over the tokens with their own weights (stacked into (segments, D) rows, weight_rows the row of
    each token; one eps); (None, 0.0, None) for no norm."""
    if norm is None:
        return None, 0.0, None
    if isinstance(norm, list):
        parts = [_norm_parameters(segment, tokens, device) for _, _, segment in norm]
        if any(part[1] != parts[0][1] for part in parts):
            raise ValueError("Segments of a fused q/k norm must share their epsilon")
        rows = torch.zeros(tokens, dtype=torch.int32, device=device)
        for index, (start, stop, _) in enumerate(norm):
            rows[start:stop] = index
        return torch.stack([part[0] for part in parts]), parts[0][1], rows
    if isinstance(norm, tuple):
        return *norm, None
    return norm.weight, torch.finfo(torch.float32).eps if norm.eps is None else norm.eps, None


def norm_rope_query_sample(q, ids, rope, q_norm, core, *, interleaved=False, rope_first=False):
    """Apply the fused quantizer's per-head norm and the original positions' RoPE to sampled Q rows."""
    if isinstance(q_norm, list) or is_indexed_rope(rope) or (rope is not None and (rope.ndim not in (5, 6) or rope.shape[3] > 64)):
        return None
    norm = _norm_parameters(q_norm, q.size(1), q.device)
    weight = norm[0]
    if weight is not None and (weight.device != q.device or weight.dtype not in (q.dtype, torch.float32)
                               or weight.ndim not in (1, 2) or weight.size(-1) != 128 or weight.stride(-1) != 1):
        return None
    return core.sample_projected_query(q, ids, rope, norm, interleaved=interleaved, rope_first=rope_first)


def split_half_norm_rope_quant_(q, k, rope, q_norm, k_norm, core, settings, *, interleaved=False, rope_first=False, round_cosine=False, valid_rows=None):
    """The staged SageAttention 2 quantization of q and / or k (batch, tokens, heads, head_dim; the other None) fused with their
    per-head RMSNorm (a module with .weight and .eps, a (weight, eps) tuple, None, or segments [(start, stop, module or tuple)] over
    the tokens, each with its own weights, in the activation dtype or FP32: a joint attention's streams; a tuple's weight may hold one
    row per head, (heads, head_dim)) and RoPE (rope: (1 | batch, tokens, 1 | heads, pairs, 2) cos / sin, one table for all heads or one per head,
    or (..., pairs, 2, 2) rotation matrices [[cos, -sin], [sin, cos]], read through their strides; None for no rotation; channel p
    with p + pairs, or interleaved 2p with 2p + 1): (q_quantized, k_quantized) as the core's staged_quantize_q / staged_quantize_k
    return them, quantized from the FP32 rotated rows (one rounding fewer than the in-place kernel followed by the core's
    quantizer), k's mean from FP32 partial sums. The CUDA per-warp query path preserves the rotation's 16-bit rounding.
    round_cosine reproduces native 16-bit mul_ then addcmul_ (round the cosine product and the final rotation before packing).
    valid_rows: a contiguous device bool per token in batch order. Exclude unused rows from the key mean and block scales.
    rope_first rotates before the norm (Hi3D), both in FP32. Padded heads get INT8 rows with zeros beyond head_dim.
    The caller releases k after packing. A core with recycle_query enabled may pack into the disposable q projection
    before staged_attention writes its output there. Other calls preserve q during packing. None where the fusion does not apply
    (a core without fused_qk_layouts or a quantization layout the kernels do not reproduce, no CUDA inference, attended head_dim not
    64 / 128, norm weights on another device / dtype): the caller runs norm_rope and the core's quantizers."""
    x = q if q is not None else k
    width = settings.get("padded_dim") or x.shape[-1]
    layouts = core.fused_qk_layouts(settings, x.shape[-1]) if _qk_quant is not None and hasattr(core, "fused_qk_layouts") else None
    # the kernel reads the weights in their own dtype (FP32 scales of some INT8 checkpoints included) and multiplies in FP32
    warp_query = getattr(core, "fused_warp_query", None) if layouts is None and k is None else None
    warp_key = getattr(core, "fused_warp_key", None) if layouts is None and q is None else None
    if (layouts is None and warp_query is None and warp_key is None) or width not in (64, 128) or not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)):
        return None
    if round_cosine and layouts is None and not getattr(core, "fused_round_cosine", False):
        return None
    if layouts is None and is_indexed_rope(rope) and not getattr(core, "fused_indexed_rope", False):
        return None  # Older staged packers accept only expanded frequency tables.
    q_weight, q_eps, q_rows = _norm_parameters(q_norm if q is not None else None, x.shape[1], x.device)
    k_weight, k_eps, k_rows = _norm_parameters(k_norm if k is not None else None, x.shape[1], x.device)
    if not all(w.device == x.device and w.dtype in (x.dtype, torch.float32) for w in (q_weight, k_weight) if w is not None):
        return None
    options = {"interleaved": interleaved, "rope_first": rope_first}
    if round_cosine:
        options["round_cosine"] = True
    if valid_rows is not None:
        if (valid_rows.dtype != torch.bool or valid_rows.device != x.device or not valid_rows.is_contiguous()
                or valid_rows.numel() != x.shape[0] * x.shape[1]):
            raise ValueError("Expected one contiguous boolean per projected token")
        if layouts is None and "valid_lengths" not in settings:
            return None
        if layouts is not None:
            options["valid_rows"] = valid_rows
    if warp_key is not None:
        key = warp_key(k, rope, (k_weight, k_eps, k_rows), settings, **options)
        return None if key is None else (None, key)
    if warp_query is not None:
        query = warp_query(q, rope, (q_weight, q_eps, q_rows), settings, **options)
        return None if query is None else (query, None)
    quantized = [None, None]
    if k is not None:
        layout, block, sm_scale, scale_eps = layouts["k"]
        mean = settings.get("k_mean")  # a cached prefix's mean (staged_quantize_k), else k's own
        mean = _qk_quant.norm_rope_mean(k, k_weight, rope, k_eps, weight_rows=k_rows, **options) if mean is None else mean.expand(k.shape[0], -1, -1)
        quantized[1] = _qk_quant.norm_rope_quantize(k, k_weight, rope, k_eps, layout, block, mean=mean, sm_scale=sm_scale, scale_eps=scale_eps,
                                                    weight_rows=k_rows, width=width, **options)
        del mean
    if q is not None:
        layout, block, sm_scale, scale_eps = layouts["q"]
        recycle = hasattr(core, "fused_query_recycle") and core.fused_query_recycle(q, settings)
        quantized[0] = _qk_quant.norm_rope_quantize(q, q_weight, rope, q_eps, layout, block, sm_scale=sm_scale, scale_eps=scale_eps,
                                                    weight_rows=q_rows, width=width, recycle=recycle, **options)
    return tuple(quantized)


def sol_rms_rope_(x, weight, rope, eps):
    if choose(owned_triton=_triton is not None and cuda_inference(x)):
        return _triton.rms_rope_(x, weight, rope, eps)
    from shared.sol_attn import rms_norm_rope_
    rms_norm_rope_(x, weight, rope, eps)
    torch.autograd.graph.increment_version(x)
    return x


def _compact_rope_layout(x, cache, layout):
    dtype = torch.float32 if cache.use_fp32_freqs else x.dtype
    return (len(layout.axis_cos) in (1, 3) and 1 <= len(layout.grid_sizes) <= 3
            and 0 <= cache.pad_size < len(layout.axis_cos)
            and all(t.device == x.device and t.dtype == dtype and t.is_contiguous()
                    for t in (*layout.axis_cos, *layout.axis_sin)))


def compact_rope_loop_supported(x, cache):
    """A device counter can address every layout of this cache on contiguous projected heads."""
    return (_triton is not None and cuda_inference(x) and bool(choose(owned_triton=True))
            and all(_compact_rope_layout(x, cache, layout) for layout in cache.layouts))


def compact_rope_(x, cache, layout, head_start=0, dim_head=None, token0=0, counter=None, step=0, *, head_step=0):
    """Try compact split RoPE without materializing token-sized tables.

    False leaves x untouched for the model's layout-specific PyTorch fallback.
    Norm over all heads and its prepared statistics are deliberately external.
    token0 (+ counter * step, a CUDA graph loop's turn: the native Triton kernel only): x's tokens are the layout's from that token,
    rotated with the layout's whole tables in one launch. With head_step the same counter advances the
    absolute head instead, including the padding mask.
    """
    # The native CUDA kernel keeps the eager product rounding for both BF16 and FP32 frequency tables.
    native = _triton is not None and cuda_inference(x)
    bits = not native and _bf16_bits_eligible(x, approximate=True)  # below the BF16 floor: x and BF16 tables as bits
    valid = ((native or bits)
             and x.stride(-1) == 1 and x.stride(1) == x.shape[2]
             and _compact_rope_layout(x, cache, layout)
             and (x.shape[0] <= 1 or x.stride(0) >= x.shape[1] * x.shape[2]))
    if (token0 or counter is not None) and bits or not choose("Compact Split RoPE", owned_triton=valid):
        return False
    if token0 or counter is not None:
        _triton.split_rope(x, cache, layout, head_start, dim_head, token0, counter, step, head_step)
    else:
        (_bits_triton if bits else _triton).split_rope(x, cache, layout, head_start, dim_head)
    torch.autograd.graph.increment_version(x)
    return True


def compact_interleaved_rope_(x, axes, token_start=0):
    """Try adjacent-pair RoPE on (batch, tokens, heads, dim) with three (positions, pairs, 2) axis tables.

    The last axis varies fastest. A token range can begin inside a row of the grid.
    False leaves x untouched for the layout's PyTorch fallback.
    """
    valid = (_triton is not None and cuda_inference(x, dtypes=(torch.bfloat16, torch.float16))
             and x.ndim == 4 and x.numel() and x.size(0) <= 65535 and x.size(3) in (64, 128, 256)
             and x.stride(3) == 1 and x.stride(2) >= x.size(3) and x.stride(1) >= x.size(2) * x.stride(2)
             and (x.size(0) == 1 or x.stride(0) >= x.size(1) * x.stride(1))
             and len(axes) == 3 and axes[0].dtype in (torch.float32, x.dtype)
             and all(a.ndim == 3 and a.size(2) == 2 and a.size(1) > 0 and a.dtype == axes[0].dtype
                     and a.device == x.device and a.is_contiguous() for a in axes)
             and sum(a.size(1) for a in axes) * 2 == x.size(3)
             and 0 <= token_start and token_start + x.size(1) <= axes[0].size(0) * axes[1].size(0) * axes[2].size(0))
    if not choose("Compact Interleaved RoPE", owned_triton=valid):
        return False
    _triton.interleaved_grid_rope_(x, axes, token_start)
    torch.autograd.graph.increment_version(x)
    return True


def zero_center_rms_norm(x_list, weight, eps, *, offset_in_weight_dtype=False):
    """FP32 RMSNorm with the weight stored around zero: (weight + 1) added in FP32, or in the weight's dtype first (Krea 2's
    `scale + 1.0` on a BF16 parameter), then the product in FP32 and one final rounding. With the offset in the weight's dtype on a
    16-bit CUDA tensor, PyTorch's fused kernel does that arithmetic in FP32 without materializing FP32 copies of x (two of them cost
    a Krea 2 block 25 MiB of peak)."""
    x = take(x_list)
    if offset_in_weight_dtype and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and weight.dtype == x.dtype:
        return F.rms_norm(x, (x.shape[-1],), weight + 1, eps)
    scale = (weight + 1).float() if offset_in_weight_dtype else weight.float() + 1
    return F.rms_norm(x.float(), (x.shape[-1],), scale, eps).to(x.dtype)


def sigmoid_gate_(x, gate_list):
    """x *= sigmoid(gate) in place, with PyTorch's native sigmoid rounding; the gate is consumed (its sigmoid is taken in place)."""
    gate = take(gate_list)
    return x.mul_(gate.sigmoid_())


def rms_norm_rounded(x_list, eps=1e-6, *, manual=False):
    """Unweighted FP32 RMSNorm, rounded before a caller's weight multiply.

    Flux uses explicit square/mean/rsqrt; SenseNova uses native rms_norm. Keep
    those reductions distinct, and leave weight promotion to the norm module.
    """
    x = take(x_list)
    dtype = x.dtype
    x = x.float()
    if manual:
        x = x * torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
    else:
        x = F.rms_norm(x, (x.shape[-1],), eps=eps)
    return x.to(dtype)


def matrix_rope(x_list, freqs):
    """FP32 matrix rotation with separate products, followed by a final cast."""
    x = take(x_list)
    shape, dtype = x.shape, x.dtype
    x = x.float().reshape(*shape[:-1], -1, 1, 2)
    output = freqs[..., 0] * x[..., 0]
    x = freqs[..., 1] * x[..., 1]
    return output.add_(x).reshape(shape).to(dtype)


def rounded_rms_rope_(x, rope, norm, *, bias=None, rotated=None):
    """Consume x, apply FP32 per-head RMSNorm and split-half rotation with rounding after each.
    Return the rotated x for a query. With a separate, disjoint destination rotated, write the
    rotation there and return the normalized, unrotated keys for the cache. Both x and rotated can be overwritten."""
    out = x if rotated is None else rotated
    weight = norm.weight
    if (_triton is not None and cuda_inference(x) and x.ndim == 4 and x.size(-1) == 128 and 0 < x.numel() < 2**31
            and x.is_contiguous() and out.is_contiguous() and out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
            and weight is not None and weight.shape == (128,) and weight.is_contiguous() and weight.device == x.device
            and rope.shape == (1, x.size(1), 1, 64, 2) and rope.dtype == torch.float32 and rope.device == x.device and rope.is_contiguous()
            and (bias is None or (bias.shape == (128,) and bias.device == x.device and bias.dtype == x.dtype and bias.is_contiguous()))
            and choose("Rounded RMSNorm + RoPE", owned_triton=True)):
        _triton.rounded_rope_(out, x, rope, False, bias, (weight, norm.eps, rotated is not None))
        return x
    raw = norm(x)
    rounded_norm_rope_(out, rope, source=raw, bias=bias)
    return out if rotated is None else raw


def rounded_norm_rope_(x, rope, norm=None, *, interleaved=False, source=None, bias=None):
    """Native per-head norm, rounded to the projection dtype, then paired FP32 rotation into x; of source (same shape) instead of x when
    given, x then only written. Optional channel bias is added after rounding the rotation."""
    source = x if source is None else source
    if (x.ndim != 4 or rope.ndim != 5 or rope.device != x.device or rope.size(0) not in (1, x.size(0))
            or rope.size(1) != x.size(1) or rope.size(2) not in (1, x.size(2)) or rope.shape[-2:] != (x.size(3) // 2, 2)
            or x.size(3) % 2):
        raise ValueError("Expected a full rotary table for the projection's tokens, heads and channel pairs.")
    if (_triton is not None and cuda_inference(x, dtypes=(torch.bfloat16, torch.float16))
            and x.shape[-1] in (32, 64, 128, 256) and x.stride(-1) == 1
            and (bias is None or (bias.shape == (x.size(-1),) and bias.device == x.device and bias.dtype == x.dtype and bias.is_contiguous()))):
        normalized = source if norm is None else norm(source)
        return _triton.rounded_rope_(x, normalized, rope, interleaved, bias)
    rows = max(1, (64 << 20) // (x.shape[0] * x.shape[2] * x.shape[3] * 4))
    for first in range(0, x.size(1), rows):
        part = source[:, first:first + rows]
        values = (part if norm is None else norm(part).to(x.dtype)).float()
        table = rope[:, first:first + rows]
        x[:, first:first + rows].copy_(paired_rope_(values, table[..., 0], table[..., 1], interleaved=interleaved))
    if bias is not None:
        x.add_(bias)


def paired_rope_(x, cosine, sine, scratch=None, *, interleaved=False):
    """Native multiply then addcmul; borrow the destination and optional scratch."""
    if interleaved:
        first, second = x[..., 0::2], x[..., 1::2]
    else:
        first, second = x.chunk(2, dim=-1)
    if scratch is None:
        scratch = first.clone()
    else:
        scratch = scratch[tuple(slice(0, size) for size in first.shape)]
        scratch.copy_(first)
    first.mul_(cosine).addcmul_(second, sine, value=-1)
    second.mul_(cosine).addcmul_(scratch, sine)
    return x


def paired_qk_rope_(x, cosine, sine):
    """Interleaved rotation of adjacent Q/K heads in B,T,H,D order, rounding the cosine product to the projection dtype."""
    cosine, sine = cosine.to(x), sine.to(x)
    if (_qk_quant is not None and cuda_inference(x) and x.size(-1) == 64 and x.stride(-1) == 1
            and cosine.shape == sine.shape == (x.size(1), x.size(-1) // 2)
            and choose("Paired Q/K RoPE", owned_triton=True)):
        _qk_quant.paired_qk_(x, cosine, sine)
    else:
        paired_rope_(x, cosine[:, None], sine[:, None], interleaved=True)


def interleaved_rope(x_list, freqs):
    """Qwen Image's FP32 multiply/addcmul rotation after native norm rounding."""
    x = take(x_list)
    dtype = x.dtype
    x = x.float()
    cosine, sine = (freqs[..., i].unsqueeze(0).unsqueeze(2) for i in (0, 1))
    return paired_rope_(x, cosine, sine, interleaved=True).to(dtype)


def indexed_rope(x_list, cosine, sine, partner):
    """Native-dtype rotation with model-supplied partner indices and signs."""
    x = take(x_list)
    rotated = x[..., partner]
    return x.mul_(cosine).addcmul_(rotated, sine)


def complex_norm_rope(x_list, norm, freqs):
    x = take(x_list)
    x = norm(x).to(x.dtype)
    if freqs is None:
        return x
    rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    rotated.mul_(freqs.unsqueeze(1))
    return torch.view_as_real(rotated).flatten(3)


def matrix_rms_rope(x_list, weight, freqs, eps=1e-6):
    x = take(x_list)
    dtype = x.dtype
    x = x.float()
    x = x * x.square().mean(-1, keepdim=True).add(eps).rsqrt() * weight.float()
    pairs = x.unflatten(-1, (-1, 2)).unsqueeze(-2)
    return (freqs[..., 0] * pairs[..., 0] + freqs[..., 1] * pairs[..., 1]).flatten(-2).to(dtype)


def token_conv(x, base, delta, group, residual=None):
    """The grouped convolution along the tokens of DFlash2 drafters: out[b, t, c] = sum over taps k of (base[k, c] + delta[b, t, k, c // group]) * x[b, t - k, c],
    x (B, T, C) 16-bit with unit channel stride, base (taps, C), delta (B, T, taps, C // group) with unit group stride; added in place to residual when given. One Triton
    pass in FP32 rounded once (token_conv_triton); None where it cannot run (the caller keeps its own path)."""
    if (not cuda_inference(x, dtypes=(torch.bfloat16, torch.float16)) or x.stride(-1) != 1 or delta.stride(-1) != 1 or base.device != x.device
            or not choose("Token Convolution", owned_triton=True)):
        return None
    try:
        from . import token_conv_triton
    except ImportError:  # no Triton
        return None
    return token_conv_triton.token_conv(x, base.contiguous(), delta, group, residual)
