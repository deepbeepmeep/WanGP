# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""N-source set fusion.

Per source i (any number N, any order):
- the normalised splat map X_i ``[C_x, 4H, 4W]`` and log-coverage k_i are pixel-unshuffled ×4 to LR
  tokens, together with the temporal distance |Δt_i|;
- a shared 1×1 MLP gives an embedding e_i (``embed`` channels) and logits a_i: one for token-level
  fusion and 16 sub-pixel logits that, pixel-shuffled, weight the RGB base at HR resolution
  (one weight per 4×4 block would make the base blocky);
- reductions over sources: Σ softmax(a_i) e_i, mean, variance and maximum of e → ``4 · embed``
  channels for the decoder; the RGB base is Σ softmax(a_i^HR) · RGB_i.

All reductions are symmetric in the sources, so the result does not depend on their order and
N = 1 … 16 work with the same weights (plate mode).

"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from postprocessing.obssplat.core.models.splat import ops as splat_ops

LOG_COVERAGE_RANGE = (-10.0, 5.0)

# SetFusion's source tokens under BF16 autocast on CUDA: "aten" (source_tokens, as traced by the
# compiler) or "triton" (obssplat.models.fusion_tokens_triton: the same BF16 tokens, one kernel each way;
# same values). A process-wide runtime choice, not model config.
TOKEN_IMPLS = ("aten", "triton")
_fused_tokens = None  # obssplat.models.fusion_tokens_triton.source_tokens_bf16 when "triton"
_splat_tokens = None  # inference-only splat directly to the padded source tokens
PAD_TOKENS = True  # "triton" tokens only: channels padded to a multiple of 8 for embed.0


def set_tokens_impl(name: str) -> None:
    global _fused_tokens, _splat_tokens
    if name not in TOKEN_IMPLS:
        raise ValueError(f"fusion token implementation must be one of {TOKEN_IMPLS}, got {name!r}")
    if name == "triton":
        from postprocessing.obssplat.core.models.fusion_tokens_triton import source_tokens_bf16
        from postprocessing.obssplat.core.models.splat.token_blur import splat_source_tokens

        _splat_tokens = splat_source_tokens
        _fused_tokens = source_tokens_bf16
    else:
        _splat_tokens = None
        _fused_tokens = None


def source_tokens(
    maps: torch.Tensor, log_coverage: torch.Tensor, dt: torch.Tensor, scale: int, coverage: bool
) -> torch.Tensor:
    """Per-source LR tokens ``[B·N, s²·(C_x [+ 1]) + 1, H, W]``: pixel-unshuffled maps (and clamped
    log-coverage) plus the temporal distance |Δt|."""
    b, n = maps.shape[:2]
    if maps.device.type == "cpu" and coverage and not torch.is_grad_enabled():
        return _source_tokens_cpu(maps, log_coverage, dt, scale)
    x = torch.cat([maps, log_coverage.clamp(*LOG_COVERAGE_RANGE)], dim=2) if coverage else maps
    tokens = F.pixel_unshuffle(x.flatten(0, 1), scale)
    dt_map = dt.reshape(b * n, 1, 1, 1).to(tokens.dtype).expand(-1, 1, *tokens.shape[2:])
    return torch.cat([tokens, dt_map], dim=1)


def _source_tokens_cpu(
    maps: torch.Tensor, log_coverage: torch.Tensor, dt: torch.Tensor, scale: int
) -> torch.Tensor:
    """:func:`source_tokens` (with coverage) written into one tensor: the pixel-unshuffle as a permuted copy
    (CPU pixel_unshuffle is slow), no concatenations. The same values."""
    b, n, c, hh, ww = maps.shape
    bn, s = b * n, scale
    h, w = hh // s, ww // s
    out = maps.new_empty(bn, (c + 1) * s * s + 1, h, w)
    out[:, : c * s * s].view(bn, c, s, s, h, w).copy_(
        maps.reshape(bn, c, h, s, w, s).permute(0, 1, 3, 5, 2, 4)
    )
    torch.clamp(
        log_coverage.reshape(bn, 1, h, s, w, s).permute(0, 1, 3, 5, 2, 4),
        *LOG_COVERAGE_RANGE,
        out=out[:, c * s * s : (c + 1) * s * s].view(bn, 1, s, s, h, w),
    )
    out[:, -1] = dt.reshape(bn, 1, 1).to(out.dtype)
    return out


class SetFusion(nn.Module):
    def __init__(
        self,
        map_ch: int,
        embed: int = 64,
        scale: int = 4,
        rgb_slice: slice | None = None,
        coverage: bool = True,
    ):
        super().__init__()
        self.scale, self.embed_ch, self.coverage = scale, embed, coverage
        self.rgb_slice = rgb_slice if rgb_slice is not None else slice(map_ch - 3, map_ch)
        token_ch = scale * scale * (map_ch + int(coverage)) + 1
        self.embed = nn.Sequential(
            nn.Conv2d(token_ch, embed, 1), nn.LeakyReLU(0.1), nn.Conv2d(embed, embed, 1)
        )
        self.logits = nn.Conv2d(embed, 1 + scale * scale, 1)
        # memory format of the fused tokens (the same values in either): channels-last when the model
        # runs channels-last (``obssplat.api.configure_runtime`` sets it), so that the decoder reads them without a layout
        # copy and their gradient, which its convolutions return channels-last, needs no copy back
        # into a contiguous tangent
        self.out_memory_format = torch.contiguous_format

    @property
    def out_channels(self) -> int:
        return 4 * self.embed_ch

    def _fused_tokens_apply(self, maps: torch.Tensor, dt: torch.Tensor) -> bool:
        dev = maps.device.type
        rgb = self.rgb_slice
        return (
            _fused_tokens is not None
            and maps.is_cuda
            and maps.dtype == torch.float32
            and self.coverage
            and not dt.requires_grad
            and rgb.step in (None, 1)
            and rgb.start is not None
            and rgb.stop == rgb.start + 3
            and torch.is_autocast_enabled(dev)
            and torch.get_autocast_dtype(dev) == torch.bfloat16
        )

    def _embed_padded(self, tokens: torch.Tensor) -> torch.Tensor:
        conv = self.embed[0]
        pad = tokens.shape[1] - conv.weight.shape[1]
        w0 = F.pad(conv.weight, (0, 0, 0, 0, 0, pad))
        return self.embed[2](self.embed[1](F.conv2d(tokens, w0, conv.bias)))

    def fuse_splat(
        self,
        payload: torch.Tensor,
        pos: torch.Tensor,
        weight: torch.Tensor,
        dt: torch.Tensor,
        hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Splat the sources and perform set fusion, eliding intermediate HR maps in inference."""
        return self._fuse_splat(payload, pos, weight, dt, hw, None)

    def _fuse_splat(self, payload, pos, weight, dt, hw, projection):
        """With an inference projection, return decoder features and an optionally subpixel-packed base."""
        if (
            not torch.is_grad_enabled()
            and splat_ops.get_impl() == "triton"
            and PAD_TOKENS
            and self.scale == 4
            and payload.shape[-1] < 64
            and self._fused_tokens_apply(payload, dt)
        ):
            pair = (
                dt.shape[1] == 2
                and self.embed_ch == 64
                and self.embed[0].in_channels <= 1024
                and self.out_memory_format == torch.channels_last
                and self.embed[0].weight.dtype == torch.float32
            )
            if pair:
                from postprocessing.obssplat.core.models.fusion_pair import fusion_pair, splat_pair

                layers = (self.embed[0], self.embed[2], self.logits)
                if projection is not None:
                    layers += (projection,)
                weights = [m.weight for m in layers]
                biases = [m.bias for m in layers]
            with torch.autocast(payload.device.type, enabled=False):
                if (
                    pair
                    and projection is not None
                    and torch.cuda.get_device_capability(payload.device) in ((8, 9), (12, 0))
                ):
                    return splat_pair(payload, pos, weight, dt, *hw, self.rgb_slice.start, weights, biases)
                tokens, rgb = _splat_tokens(
                    payload, pos, weight, dt, *hw, self.rgb_slice.start, pair and projection is not None
                )
            if pair:
                return fusion_pair(tokens, rgb, weights, biases)
            fused, base = self._reduce(self._embed_padded(tokens), rgb)
        else:
            maps, lc = splat_ops.splat(payload, pos, weight, (hw[0] * 4, hw[1] * 4))
            fused, base = self(maps.unflatten(0, dt.shape), lc.unflatten(0, dt.shape), dt)
        return (fused if projection is None else projection(fused)), base

    def forward(
        self, maps: torch.Tensor, log_coverage: torch.Tensor, dt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``maps [B, N, C_x, 4H, 4W]``, ``log_coverage [B, N, 1, 4H, 4W]``, ``dt [B, N]`` →
        (fused tokens ``[B, 4·embed, H, W]``, RGB base ``[B, 3, 4H, 4W]`` in FP32, or FP64 for FP64 input)."""
        if self._fused_tokens_apply(maps, dt):
            # the BF16 tokens autocast would hand the first convolution, and the RGB maps as a copy
            # (their gradient comes back to the op's backward, which writes the maps' whole gradient)
            if PAD_TOKENS:
                # aligned channels for the first convolution (zero tokens x zero weights)
                from postprocessing.obssplat.core.models.fusion_tokens_triton import source_tokens_bf16_padded

                conv0 = self.embed[0]
                c_in = conv0.weight.shape[1]
                pad = -c_in % 8
                tokens, rgb = source_tokens_bf16_padded(
                    maps, log_coverage, dt, self.scale, self.rgb_slice.start, c_in + pad
                )
                e = self._embed_padded(tokens)
            else:
                tokens, rgb = _fused_tokens(maps, log_coverage, dt, self.scale, self.rgb_slice.start)
                e = self.embed(tokens)
        else:
            e = self.embed(source_tokens(maps, log_coverage, dt, self.scale, self.coverage))
            rgb = maps[:, :, self.rgb_slice]
        return self._reduce(e, rgb)

    def _reduce(self, e, rgb):
        b, n = rgb.shape[:2]
        acc = torch.float64 if rgb.dtype == torch.float64 else torch.float32  # at least FP32
        logits = self.logits(e).to(acc)
        e = e.unflatten(0, (b, n))
        with torch.autocast(rgb.device.type, enabled=False):
            token_w = logits[:, :1].unflatten(0, (b, n)).softmax(dim=1)  # [B, N, 1, H, W]
            ef = e.to(acc)
            mean = ef.mean(1)
            # population variance over the sources, two-pass (the generic ``var`` reduction over a short
            # middle dimension is single-threaded and very slow on the CPU)
            var = (ef - mean.unsqueeze(1)).square().mean(1)
            fused = torch.cat([(token_w * ef).sum(1), mean, var, ef.amax(1)], dim=1)
            hr_w = F.pixel_shuffle(logits[:, 1:], self.scale).unflatten(0, (b, n)).softmax(dim=1)
            base = (hr_w * rgb.to(acc)).sum(1)
        fused = fused.to(e.dtype)
        if self.out_memory_format != torch.contiguous_format:
            fused = fused.contiguous(memory_format=self.out_memory_format)
        return fused, base
