# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3's segment rotation (rotary.apply_rotary with low_precision=True: each product rounded to the activation dtype, then their sum)
in one Triton pass that writes its result where it is kept (a KV cache's rows), instead of the FP32 copy, partner gather, products, sums,
roundings and copies of the PyTorch path. Bit-identical: a product of two 16-bit values is exact in FP32, the roundings are the same."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ROWS", "XR", "OR"])
def _segment_rope(X, OUT, COS, SIN, PARTNER, ROWS, XR, OR, BLOCK: tl.constexpr, IN_PLACE: tl.constexpr, ROUND_PRODUCTS: tl.constexpr):
    """BLOCK rows of 128 channels: out[c] = round(round(x[c] cos[c]) + round(x[partner[c]] sin[c])), COS / SIN the cosine and the signed
    sine of each channel's pair (FP32), rows at strides XR / OR. IN_PLACE (OUT is X): every value of the program's rows read before any is
    written (one program owns its rows)."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel = tl.arange(0, 128)
    mask = (row < ROWS)[:, None]
    source = X + row[:, None] * XR
    value = tl.load(source + channel[None, :], mask, 0).to(tl.float32)
    other = tl.load(source + tl.load(PARTNER + channel).to(tl.int64)[None, :], mask, 0).to(tl.float32)
    if IN_PLACE:
        tl.debug_barrier()
    dtype = OUT.dtype.element_ty
    first = value * tl.load(COS + channel)[None, :]
    second = other * tl.load(SIN + channel)[None, :]
    if ROUND_PRODUCTS:  # Editing rounds twice, Avatar pose conditioning rounds the sum only.
        first = first.to(dtype).to(tl.float32)
        second = second.to(dtype).to(tl.float32)
    tl.store(OUT + row[:, None] * OR + channel[None, :], (first + second).to(dtype), mask)


def segment_rope(x, out, cos, sin, partner, low_precision=True):
    """out (tokens, heads, 128) = the segment rotation of x (same shape, rows of 128 contiguous channels): out is x (in place) or does not
    overlap it."""
    source, target = x.reshape(-1, 128), out.view(-1, 128)
    rows = source.shape[0]
    _segment_rope[(triton.cdiv(rows, 32),)](source, target, cos, sin, partner, rows, source.stride(0), target.stride(0), 32, source.data_ptr() == target.data_ptr(),
                                            low_precision, num_warps=4, enable_fp_fusion=False)
    if not out.is_inference():
        torch.autograd.graph.increment_version(out)
    return out


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
