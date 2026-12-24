# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Building blocks of RVRT (Liang et al. 2022); tensors are channels-last ``[B, D, H, W, C]``.

Window attention runs through ``scaled_dot_product_attention`` with the relative position bias
(and the shifted-window mask) as an additive mask.

``relpos``: ``"per_head"`` is the official RVRT bias (one table column per head). V3's JAX port
reads the table with ``jnp.take`` without an axis, i.e. flat elements of the ``[entries, heads]``
table, giving one bias shared by all heads (``"v3_shared"``; only needed to load V3's weights). Per-frame 3×3 convolutions are ``Conv2d`` on
``[B·D, C, H, W]`` (equivalent to RVRT's ``Conv3d`` with kernel (1, 3, 3)).
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


PreparedWindows = tuple[torch.Tensor, list[torch.Tensor], list[int], list[float]]

_fused_body = None


def set_fused_norm(on: bool) -> None:
    """Select pipelined add/norm for the supported inference transformer blocks."""
    global _fused_body
    if on:
        from postprocessing.obssplat.core.models.encoders.rvrt.norm_triton import transformer_body

        _fused_body = transformer_body
    else:
        _fused_body = None


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, out: int | None = None, gelu: str = "tanh"):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate=gelu)
        self.fc2 = nn.Linear(hidden, out or dim)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None, norm: nn.Module | None = None
    ) -> torch.Tensor:
        if norm is not None:
            x = norm(x)
        if (
            x.is_cuda and x.ndim == 5 and not torch.is_grad_enabled() and x.is_contiguous()
            and residual is not None and residual.is_contiguous()
        ):
            # The two RVRT callers own their freshly projected residual. The
            # packed window stack already computes the MLP in 64-row tiles.
            from shared.kernels import ops

            frame_rows = x.shape[2] * x.shape[3]
            x_list = [x]
            del x
            act = "gelu" if self.act.approximate == "tanh" else "gelu_erf"
            return ops.mlp(x_list, self.fc1, self.fc2, act, residual=residual, row_multiple=frame_rows)
        out = self.fc2(self.act(self.fc1(x)))
        return out if residual is None else residual + out


def window_size_for(size: tuple[int, ...], window: tuple[int, ...], shift: tuple[int, ...]):
    """RVRT's ``get_window_size``: dimensions not larger than the window use one window, no shift."""
    use_window, use_shift = list(window), list(shift)
    for i, s in enumerate(size):
        if s <= window[i]:
            use_window[i], use_shift[i] = s, 0
    return tuple(use_window), tuple(use_shift)


def window_partition(x: torch.Tensor, window: tuple[int, int, int]) -> torch.Tensor:
    """``[B, D, H, W, C]`` → ``[B · nW, Wd·Wh·Ww, C]``."""
    b, d, h, w, c = x.shape
    x = x.view(b, d // window[0], window[0], h // window[1], window[1], w // window[2], window[2], c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, math.prod(window), c)


def window_reverse(
    windows: torch.Tensor, window: tuple[int, int, int], b: int, d: int, h: int, w: int
) -> torch.Tensor:
    x = windows.view(b, d // window[0], h // window[1], w // window[2], *window, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, d, h, w, -1)


class ShiftRegions(NamedTuple):
    """Shifted-window mask structure (see :func:`_shift_regions`)."""

    ids: torch.Tensor  # [nW, N] int16 region id of every window position
    grid: tuple[int, int, int]  # windows along (D, H, W)
    masks: torch.Tensor  # [2, 2, 2, N, N] additive mask per window class (last along D, H, W?)
    window: tuple[int, int, int] = (0, 0, 0)
    shift: tuple[int, int, int] = (0, 0, 0)


@functools.lru_cache(maxsize=64)
def _shift_regions(
    dp: int, hp: int, wp: int, window: tuple, shift: tuple, device: torch.device
) -> ShiftRegions:
    """Masks of the cyclically shifted windows without an ``[nW, N, N]`` tensor.

    The shift only mixes regions inside the *last* window along each axis: every other window
    lies in one region. So a window's mask depends only on whether it is the last one along D,
    H and W. That gives 8 classes, each a static slice of the window grid with one shared
    ``[N, N]`` mask. Memory no longer grows with the clip (a 138-frame clip's full mask was tens
    of GiB). Only static-shape ops are used, so ``torch.compile`` traces it
    without graph breaks (an earlier ``torch.unique`` / ``nonzero`` version broke the graph).
    """
    img = torch.zeros(1, dp, hp, wp, 1, device=device, dtype=torch.int16)
    count = 0
    for ds in (slice(-window[0]), slice(-window[0], -shift[0]), slice(-shift[0], None)):
        for hs in (slice(-window[1]), slice(-window[1], -shift[1]), slice(-shift[1], None)):
            for ws in (slice(-window[2]), slice(-window[2], -shift[2]), slice(-shift[2], None)):
                img[:, ds, hs, ws, :] = count
                count += 1
    ids = window_partition(img, window).squeeze(-1).contiguous()
    nd, nh, nw = dp // window[0], hp // window[1], wp // window[2]
    reps = [
        (ld * (nd - 1) * nh + lh * (nh - 1)) * nw + lw * (nw - 1)
        for ld in (0, 1)
        for lh in (0, 1)
        for lw in (0, 1)
    ]
    masks = torch.stack([shift_mask(ids[r]) for r in reps]).view(2, 2, 2, *ids.shape[1:], ids.shape[1])
    return ShiftRegions(ids, (nd, nh, nw), masks, tuple(window), tuple(shift))


def shift_mask(ids: torch.Tensor) -> torch.Tensor:
    """Additive mask ``[N, N]`` (0 / −100) of one window's region ids."""
    return torch.where(ids[:, None] != ids[None, :], -100.0, 0.0)


def _class_slices(count: int) -> tuple[tuple[int, slice], ...]:
    """(is_last, slice) of the window classes along one axis: all but the last window, the last."""
    return ((0, slice(0, count - 1)), (1, slice(count - 1, count))) if count > 1 else ((1, slice(0, 1)),)


def relative_position_index(window: tuple[int, int, int]) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(*(torch.arange(w) for w in window), indexing="ij")).flatten(1)
    rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
    rel = rel + torch.tensor([w - 1 for w in window])
    rel[:, :, 0] *= (2 * window[1] - 1) * (2 * window[2] - 1)
    rel[:, :, 1] *= 2 * window[2] - 1
    return rel.sum(-1)


RELPOS = ("per_head", "v3_shared")
ATTENTION_IMPLS = ("sdpa", "flex", "triton")
_attention_impl = "sdpa"
_grid_attention = True  # "triton": attention on the unpartitioned clip (STL._attention_grid); off: benchmarks
def set_attention_impl(name: str) -> None:
    """Window attention: ``"sdpa"`` (default; one SDPA call per window class), ``"flex"`` (one
    FlexAttention kernel inside compiled graphs; eager uses SDPA, FlexAttention's eager
    path is a slow reference), or the fused Triton window kernels."""
    global _attention_impl
    if name not in ATTENTION_IMPLS:
        raise ValueError(f"attention implementation must be one of {ATTENTION_IMPLS}, got {name!r}")
    _attention_impl = name


def _compiling() -> bool:
    """``torch.compiler.is_compiling`` (a seam for tests: patching torch's own function confuses Dynamo)."""
    return torch.compiler.is_compiling()


def window_flex_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, regions: ShiftRegions | None
) -> torch.Tensor:
    """The SDPA path of :class:`WindowAttention` as one FlexAttention call: ``q, k, v [B·nW,
    heads, N, d]``, ``bias [heads, N, N]``. The additive term per window class (bias + shift mask)
    is rounded to q's dtype exactly as the SDPA masks are, and added to the FP32 scores."""
    from torch.nn.attention.flex_attention import flex_attention

    bw = q.shape[0]
    if regions is None:
        table = bias.to(q.dtype)

        def score_mod(score, b, h, q_idx, kv_idx):
            return score + table[h, q_idx, kv_idx]

        return flex_attention(q, k, v, score_mod=score_mod)
    nd, nh, nw = regions.grid
    n = q.shape[2]
    table = (bias.unsqueeze(0) + regions.masks.reshape(8, 1, n, n).to(bias.dtype)).to(q.dtype)
    window = torch.arange(bw, device=q.device) % (nd * nh * nw)  # windows are (clip, D, H, W)-major
    last = [window // (nh * nw) == nd - 1, (window // nw) % nh == nh - 1, window % nw == nw - 1]
    cls = last[0].int() * 4 + last[1].int() * 2 + last[2].int()  # index into masks[ld, lh, lw]

    def score_mod_shifted(score, b, h, q_idx, kv_idx):
        return score + table[cls[b], h, q_idx, kv_idx]

    return flex_attention(q, k, v, score_mod=score_mod_shifted)


def _window_classes(bw: int, grid: tuple[int, int, int], device) -> torch.Tensor:
    """Shift-mask class of each of ``bw`` windows (clip, D, H, W)-major: 4·last_D + 2·last_H + last_W
    (the index into ``ShiftRegions.masks`` flattened to 8)."""
    nd, nh, nw = grid
    window = torch.arange(bw, device=device) % (nd * nh * nw)
    last = [window // (nh * nw) == nd - 1, (window // nw) % nh == nh - 1, window % nw == nw - 1]
    return last[0].long() * 4 + last[1].long() * 2 + last[2].long()


class WindowAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        window: tuple[int, int, int],
        heads: int,
        qkv_bias: bool = True,
        relpos: str = "per_head",
    ):
        super().__init__()
        if relpos not in RELPOS:
            raise ValueError(f"relpos must be one of {RELPOS}, got {relpos!r}")
        self.heads, self.relpos = heads, relpos
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(math.prod(2 * w - 1 for w in window), heads)
        )
        self.register_buffer("relative_position_index", relative_position_index(window), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def bias(self, n: int) -> torch.Tensor:
        """Relative-position bias ``[heads, N, N]`` of an N-token window (a strided view)."""
        index = self.relative_position_index[:n, :n].reshape(-1)
        if self.relpos == "per_head":
            return self.relative_position_bias_table[index].view(n, n, -1).permute(2, 0, 1)
        return self.relative_position_bias_table.flatten()[index].view(1, n, n).expand(self.heads, n, n)

    def forward(self, x: torch.Tensor, regions: ShiftRegions | None) -> torch.Tensor:
        """``x [B · nW, N, C]``; ``regions`` from :func:`_shift_regions` for shifted windows."""
        bw, n, c = x.shape
        qkv = self.qkv(x)
        bias = self.bias(n)
        if _attention_impl == "triton" and x.is_cuda:
            from postprocessing.obssplat.core.models.encoders.rvrt import window_attn_triton

            if window_attn_triton.supported(n, c // self.heads):
                return self.proj(window_attn_triton.window_attention(qkv, bias, self.heads, regions))
        q, k, v = qkv.view(bw, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        if _attention_impl == "flex" and _compiling():
            out = window_flex_attention(q, k, v, bias, regions)
            return self.proj(out.transpose(1, 2).reshape(bw, n, c))
        if regions is None:
            # fused SDPA kernels need a mask with a contiguous last dimension (the permuted bias is not)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias.unsqueeze(0).to(q.dtype).contiguous()
            )
            return self.proj(out.transpose(1, 2).reshape(bw, n, c))
        # one SDPA call per window class (≤ 8 static slices of the window grid, one mask each)
        nd, nh, nw = regions.grid
        grid_shape = (bw // (nd * nh * nw), nd, nh, nw, self.heads, n, c // self.heads)
        q, k, v = (t.reshape(grid_shape) for t in (q, k, v))
        out = q.new_empty(grid_shape)
        for ld, sd in _class_slices(nd):
            for lh, sh in _class_slices(nh):
                for lw, sw in _class_slices(nw):
                    sel = (slice(None), sd, sh, sw)
                    part = q[sel].shape
                    # a 4-D mask [1, heads, N, N]: the fused CPU kernel takes 2-D / 4-D masks only (a 3-D
                    # one falls back to the unfused math path, ~10× slower on the CPU); same values
                    attn_mask = (
                        (bias + regions.masks[ld, lh, lw].to(bias.dtype))
                        .to(q.dtype)
                        .unsqueeze(0)
                        .contiguous()
                    )
                    attended = F.scaled_dot_product_attention(
                        *(t[sel].reshape(-1, self.heads, n, c // self.heads) for t in (q, k, v)),
                        attn_mask=attn_mask,
                    )
                    out[sel] = attended.view(part)
        return self.proj(out.view(bw, self.heads, n, -1).transpose(1, 2).reshape(bw, n, c))


class STL(nn.Module):
    """Swin transformer layer (window attention + MLP), with optional cyclic shift."""


    def __init__(self, dim, heads, window, shift, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.window, self.shift = tuple(window), tuple(shift)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, self.window, heads, relpos=relpos)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), gelu=gelu)

    def _attention(self, x: torch.Tensor, mask: ShiftRegions | None) -> torch.Tensor:
        b, d, h, w, c = x.shape
        window, shift = window_size_for((d, h, w), self.window, self.shift)
        grid_out = self._attention_grid(x, window, shift)
        if grid_out is not None:
            return grid_out
        x = self.norm1(x)
        pads = [(window[i] - s % window[i]) % window[i] for i, s in enumerate((d, h, w))]
        x = F.pad(x, (0, 0, 0, pads[2], 0, pads[1], 0, pads[0]))
        _, dp, hp, wp, _ = x.shape
        shifted = any(s > 0 for s in shift)
        if shifted:
            x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
        out = self.attn(window_partition(x, window), mask if shifted else None)
        x = window_reverse(out.view(-1, *window, c), window, b, dp, hp, wp)
        if shifted:
            x = torch.roll(x, shifts=shift, dims=(1, 2, 3))
        return x[:, :d, :h, :w]

    def _attention_grid(self, x: torch.Tensor, window: tuple, shift: tuple) -> torch.Tensor | None:
        """``attention_impl == "triton"``: the window attention on the unpartitioned clip (no pad /
        roll / partition copies; ``window_attn_triton.window_attention_grid``), or None (other
        implementations, unsupported shapes, padding with gradients)."""
        if _attention_impl != "triton" or not _grid_attention or not x.is_cuda:
            return None
        from postprocessing.obssplat.core.models.encoders.rvrt import window_attn_triton

        d, h, w, c = x.shape[1:]
        n = math.prod(window)
        if not window_attn_triton.supported(n, c // self.attn.heads):
            return None
        padded = any(s % win for s, win in zip((d, h, w), window, strict=True))
        if padded and torch.is_grad_enabled():
            return None  # the kernel's backward has no padding tokens: the SDPA-style path below
        qkv = self.attn.qkv(self.norm1(x))
        qkv_bias = None
        if padded:  # padding tokens are zeros after the norm: their q, k, v are the linear's bias
            qkv_bias = self.attn.qkv.bias if self.attn.qkv.bias is not None else qkv.new_zeros(3 * c)
        out = window_attn_triton.window_attention_grid(
            qkv, self.attn.bias(n), self.attn.heads, window, shift, qkv_bias
        )
        return self.attn.proj(out)

    def forward(self, x: torch.Tensor, mask: ShiftRegions | None) -> torch.Tensor:
        x = x + self._attention(x, mask)
        return self.mlp(x, residual=x, norm=self.norm2)


class STG(nn.Module):
    """Group of STLs alternating unshifted and half-window-shifted windows."""

    def __init__(self, dim, depth, heads, window, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.window = tuple(window)
        self.shift = tuple(w // 2 for w in window)
        self.blocks = nn.ModuleList(
            STL(dim, heads, window, (0, 0, 0) if i % 2 == 0 else self.shift, mlp_ratio, gelu, relpos)
            for i in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, d, h, w, _ = x.shape
        window, shift = window_size_for((d, h, w), self.window, self.shift)
        padded = tuple(math.ceil(s / window[i]) * window[i] for i, s in enumerate((d, h, w)))
        mask = _shift_regions(*padded, window, shift, x.device) if any(shift) else None
        for block in self.blocks:
            x = block(x, mask)
        return x


class RSTB(nn.Module):
    """Residual Swin transformer block: x + Linear(STG(x))."""

    def __init__(self, dim, depth, heads, window, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.group = STG(dim, depth, heads, window, mlp_ratio, gelu, relpos)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.linear, "fused"):
            return self.linear.fused(self.group(x), residual=x)
        return x + self.linear(self.group(x))


class RSTBWithInputConv(nn.Module):
    """Per-frame 3×3 conv → LayerNorm → RSTBs → LayerNorm; ``[B, D, H, W, C_in]`` → ``[B, D, H, W, dim]``."""

    # Training: recompute RSTB blocks during backward to lower peak VRAM (never active in eval/no_grad).
    grad_checkpoint: bool = False

    def __init__(
        self,
        in_channels,
        dim,
        num_blocks,
        depth,
        heads,
        window,
        mlp_ratio=2.0,
        gelu="tanh",
        relpos="per_head",
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, dim, 3, padding=1)
        self.norm_in = nn.LayerNorm(dim)
        self.blocks = nn.Sequential(
            *(RSTB(dim, depth, heads, window, mlp_ratio, gelu, relpos) for _ in range(num_blocks))
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.conv_in(x))

    def conv_in(
        self,
        x: torch.Tensor | list[torch.Tensor],
        first: int = 0,
        channels: int | None = None,
        bias: bool = True,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The input conv on channels ``[first, first + channels)`` of its input (all by default): the
        conv of a concatenation is the sum of the convs of its parts (``RVRT.propagate``'s batched
        mode). ``x`` may be a list of ``[B, D, H, W, C_i]`` parts along the channel dimension."""
        parts = list(x) if isinstance(x, (list, tuple)) else [x]
        b, d, h, w = parts[0].shape[:4]
        c = sum(p.shape[-1] for p in parts)
        x = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
        weight = self.conv.weight if channels is None else self.conv.weight[:, first : first + channels]
        y = F.conv2d(
            x.reshape(b * d, h, w, c).permute(0, 3, 1, 2), weight, self.conv.bias if bias else None, padding=1
        )
        y = y.permute(0, 2, 3, 1).reshape(b, d, h, w, -1)
        return y if residual is None else residual + y

    def prepare_windows(self, size: tuple[int, int, int]) -> PreparedWindows | None:
        """Pack weight-only window terms for one propagation loop (never stored on the module)."""
        if (
            _fused_body is None
            or _attention_impl != "triton"
            or not _grid_attention
            or torch.is_grad_enabled()
            or not self.conv.weight.is_cuda
            or self.conv.out_channels != 128
            or self.norm_in.weight.dtype != torch.float32
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            return None
        from postprocessing.obssplat.core.models.encoders.rvrt.norm_triton import prepare_windows

        return prepare_windows(self, size)

    def body(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        input_delta: torch.Tensor | None = None,
        post: torch.Tensor | None = None,
        prepared: PreparedWindows | None = None,
        bf16_output: bool = False,
        consume_inputs: bool = False,
    ) -> torch.Tensor:
        """Everything after the input conv (``+ residual`` / ``post``, optional)."""
        if post is None:
            post = residual
        if (
            _fused_body is not None
            and _attention_impl == "triton"
            and _grid_attention
            and not torch.is_grad_enabled()
            and x.is_cuda
            and x.is_contiguous()
            and all(
                t is None
                or (t.is_contiguous() and t.shape == x.shape and t.dtype in (torch.float32, torch.bfloat16))
                for t in (input_delta, post)
            )
            and x.shape[-1] == 128
            and x.dtype in (torch.float32, torch.bfloat16)
            and self.norm_in.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            out = _fused_body(self, x, input_delta, post, prepared, bf16_output, consume_inputs)
            if out is not None:
                return out.bfloat16() if bf16_output else out
        if input_delta is not None:
            x = x + input_delta
        y = self.norm_in(x)
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            for block in self.blocks:
                y = checkpoint(block, y, use_reentrant=False)
            out = self.norm_out(y)
        else:
            out = self.norm_out(self.blocks(y))
        out = out if post is None else post + out
        return out.bfloat16() if bf16_output else out

def flow_warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp ``x [N, H, W, C]`` by ``flow [N, H, W, 2]`` (x, y): bilinear, zero padding (FP32)."""
    h, w = x.shape[1:3]
    with torch.autocast(x.device.type, enabled=False):
        flow = flow.float()
        ys, xs = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=flow.dtype),
            torch.arange(w, device=x.device, dtype=flow.dtype),
            indexing="ij",
        )
        gx = 2 * (xs + flow[..., 0]) / max(w - 1, 1) - 1
        gy = 2 * (ys + flow[..., 1]) / max(h - 1, 1) - 1
        out = F.grid_sample(
            x.float().permute(0, 3, 1, 2),
            torch.stack([gx, gy], -1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
    return out.permute(0, 2, 3, 1)
