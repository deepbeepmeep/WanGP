# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The grouped convolutions along the tokens of DFlash2 block drafters (lmgp BlockDraft GroupedConv): out[b, t, c] = sum over taps k of
(base[k, c] + delta[b, t, k, c // group]) * x[b, t - k, c] (rows before the first token count as zeros), the coefficients modulated per token
and group by the drafter's kernel projection. One Triton pass instead of PyTorch's 4 kernels per tap set, in FP32 rounded once (PyTorch rounds
the coefficient, each product and each partial sum to 16 bits): as precise or more. With residual, the result is added to it in place (one
rounding of the sum instead of the convolution's and the sum's)."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens"])  # token counts follow the input: one binary for every block and append length
def _token_conv(x_ptr, base_ptr, delta_ptr, out_ptr, tokens, channels, group, stride_xb, stride_xt, stride_db, stride_dt, stride_dk, stride_ob, stride_ot,
                TAPS: tl.constexpr, BLOCK: tl.constexpr, RESIDUAL: tl.constexpr):
    row = tl.program_id(0)
    b, t = row // tokens, row % tokens
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < channels
    groups = columns // group
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for tap in tl.static_range(TAPS):
        if t >= tap:
            coefficient = tl.load(base_ptr + tap * channels + columns, mask=valid, other=0.0).to(tl.float32) \
                + tl.load(delta_ptr + b * stride_db + t * stride_dt + tap * stride_dk + groups, mask=valid, other=0.0).to(tl.float32)
            total += coefficient * tl.load(x_ptr + b * stride_xb + (t - tap) * stride_xt + columns, mask=valid, other=0.0).to(tl.float32)
    destination = out_ptr + b * stride_ob + t * stride_ot + columns
    if RESIDUAL:
        total += tl.load(destination, mask=valid, other=0.0).to(tl.float32)
    tl.store(destination, total.to(out_ptr.dtype.element_ty), mask=valid)


def token_conv(x, base, delta, group, residual=None):
    """x (B, T, C) 16-bit with unit channel stride and one stride per token; base (taps, C); delta (B, T, taps, C // group) with unit group stride;
    residual (B, T, C) or None. The convolution into a new tensor, or added to residual in place (returned)."""
    batch, tokens, channels = x.shape
    taps = base.shape[0]
    out = torch.empty_like(x) if residual is None else residual
    block = min(1024, triton.next_power_of_2(channels))
    _token_conv[(batch * tokens, triton.cdiv(channels, block))](x, base, delta, out, tokens, channels, group, x.stride(0), x.stride(1), delta.stride(0), delta.stride(1), delta.stride(2),
                                                                out.stride(0), out.stride(1), taps, block, residual is not None, num_warps=4)
    if residual is not None:
        torch.autograd.graph.increment_version(out)
    return out


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
