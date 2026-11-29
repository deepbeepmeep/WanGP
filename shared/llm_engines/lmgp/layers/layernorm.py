# Adapted from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm), Copyright (c) 2025 Xingkai Yu,
# MIT License (see docs/third_party_licenses/MIT.txt). Modified for WanGP.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import torch
from torch import nn
from shared.kernels import bf16_bits
from shared.kernels.dispatch import triton_dtype_supported

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

_USE_TRITON_RMSNORM = triton is not None and tl is not None


def configure_layernorm_safe_legacy_kernels(enabled: bool) -> None:
    global _USE_TRITON_RMSNORM
    _USE_TRITON_RMSNORM = (not enabled) and triton is not None and tl is not None


if triton is not None:
    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        residual_ptr,
        weight_ptr,
        y_ptr,
        residual_out_ptr,
        x_row_stride,
        residual_row_stride,
        y_row_stride,
        residual_out_row_stride,
        n_cols,
        eps,
        HAS_RESIDUAL: tl.constexpr,
        STORE_RESIDUAL: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < n_cols

        x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            residual = tl.load(
                residual_ptr + row * residual_row_stride + offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            x = x + residual
            if STORE_RESIDUAL:
                tl.store(residual_out_ptr + row * residual_out_row_stride + offs, x, mask=mask)

        var = tl.sum(x * x, axis=0) / n_cols
        inv_rms = tl.rsqrt(var + eps)
        weight = tl.load(weight_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = x * inv_rms * weight
        tl.store(y_ptr + row * y_row_stride + offs, y, mask=mask)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


# Rows of a pass this size or smaller (decoding, speculative verification windows of at most 9 rows) reduce with the warps chosen for a
# decoding row (_small_batch_num_warps): a verification row then sums in the same order as decoding it alone, bit for bit (another warp
# count, another reduction tree: greedy decoding with drafts forked from decoding without). Prefill passes keep 4 warps.
_DECODE_PASS_ROWS = 16


def _num_warps(norm, rows: int) -> int:
    return norm._small_batch_num_warps if rows <= _DECODE_PASS_ROWS else 4


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.use_triton_rmsnorm = _USE_TRITON_RMSNORM  # the LM features' Triton switch; each call then picks the kernel its GPU and dtype run
        self._small_batch_num_warps = 4

    def _can_use_triton(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> bool:
        if not self.use_triton_rmsnorm or triton is None or tl is None:
            return False
        if not x.is_cuda or self.weight.device.type != "cuda":
            return False
        if x.stride(-1) != 1 or self.weight.stride(-1) != 1:
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if not triton_dtype_supported(x.device, x.dtype) or not triton_dtype_supported(self.weight.device, self.weight.dtype):
            return False
        if residual is not None:
            if residual.device != x.device or residual.dtype != x.dtype or residual.stride(-1) != 1:
                return False
        return int(x.shape[-1]) <= 8192

    def _can_use_bits(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> bool:
        """BF16 on a GPU whose Triton has no BF16 conversions (Turing): the kernel reading BF16 as bits (shared.kernels.bf16_bits)."""
        return (self.use_triton_rmsnorm and triton is not None and bf16_bits.applies(x) and x.stride(-1) == 1 and int(x.shape[-1]) <= 8192
                and self.weight.is_cuda and (residual is None or residual.dtype == x.dtype and residual.stride(-1) == 1))

    def _fallback_rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_float = x.float()
        var = x_float.pow(2).mean(dim=-1, keepdim=True)
        normed = x_float * torch.rsqrt(var + self.eps)
        normed *= self.weight
        return normed.to(orig_dtype)

    def _fallback_add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        summed = x.float() + residual.float()
        residual_out = summed.to(orig_dtype)
        var = summed.pow(2).mean(dim=-1, keepdim=True)
        normed = summed * torch.rsqrt(var + self.eps)
        normed *= self.weight
        return normed.to(orig_dtype), residual_out

    def _triton_rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        y_2d = torch.empty_like(x_2d)
        block_size = _next_power_of_2(int(x_2d.shape[1]))
        _rmsnorm_kernel[(x_2d.shape[0],)](
            x_2d,
            x_2d,
            self.weight,
            y_2d,
            y_2d,
            x_2d.stride(0),
            x_2d.stride(0),
            y_2d.stride(0),
            y_2d.stride(0),
            x_2d.shape[1],
            self.eps,
            HAS_RESIDUAL=False,
            STORE_RESIDUAL=False,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(self, x_2d.shape[0]),
        )
        return y_2d.view_as(x)

    def _triton_add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_2d = x.reshape(-1, x.shape[-1])
        residual_2d = residual.reshape(-1, residual.shape[-1])
        y_2d = torch.empty_like(x_2d)
        residual_out_2d = torch.empty_like(x_2d)
        block_size = _next_power_of_2(int(x_2d.shape[1]))
        _rmsnorm_kernel[(x_2d.shape[0],)](
            x_2d,
            residual_2d,
            self.weight,
            y_2d,
            residual_out_2d,
            x_2d.stride(0),
            residual_2d.stride(0),
            y_2d.stride(0),
            residual_out_2d.stride(0),
            x_2d.shape[1],
            self.eps,
            HAS_RESIDUAL=True,
            STORE_RESIDUAL=True,
            BLOCK_SIZE=block_size,
            num_warps=_num_warps(self, x_2d.shape[0]),
        )
        return y_2d.view_as(x), residual_out_2d.view_as(x)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self._can_use_bits(x, residual):
            return bf16_bits.rms_norm(x, residual, self.weight, self.eps)
        if residual is None:
            if self._can_use_triton(x):
                return self._triton_rms_forward(x)
            return self._fallback_rms_forward(x)

        if self._can_use_triton(x, residual):
            return self._triton_add_rms_forward(x, residual)
        return self._fallback_add_rms_forward(x, residual)

    def forward_list(self, state_list: list[torch.Tensor | None]) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x, residual = state_list
        state_list.clear()
        return self.forward(x, residual)


# Register after definitions to preserve Triton's line-number-sensitive cache keys.
if triton is not None:
    from shared.kernels.triton_compilation_log import install_triton_compilation_logger
    install_triton_compilation_logger()
