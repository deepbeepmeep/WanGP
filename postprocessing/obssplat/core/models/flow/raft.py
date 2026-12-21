# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""RAFT optical flow for whole clips.

Wraps torchvision's RAFT-large architecture; its weights are part of the ObsSplat weights file:

- Frames in [0, 1] are mapped to RAFT's [−1, 1] and padded (replicate, bottom / right) to a
  multiple of 8 and at least 128 px (RAFT's correlation pyramid needs 16 px feature maps); flows
  are cropped back. Flows are in LR pixels, (x, y).
- Inference encodes the unique frames of a chunk, then refines both directions of its consecutive
  pairs together. Their base correlation matrices are transposes; each direction pools along its
  own target lattice. The pyramid and recurrent buffers are local to the call.
- Only the final iteration is upsampled (torchvision upsamples every iteration); the result is
  identical.
- CUDA-graph safe: torchvision builds the coordinate grid and the correlation lookup offsets on
  the CPU and copies them to the GPU inside ``forward``, which graph capture forbids. The two
  patched methods create them on the device instead. torchvision itself is not modified.
- The correlation volume, its lookup, the coordinates and the upsampling are FP32 outside autocast;
  with ``set_precision("bf16")`` (the released model's setting) the feature / context encoders,
  the update block and the mask head run in BF16 autocast, RAFT's own mixed-precision mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.optical_flow import raft as tv_raft

from postprocessing.obssplat.core import check_abort

MIN_SIZE = 128  # 8 × 2^(levels) with RAFT's 4-level correlation pyramid
# Precision of RAFT's convolutions (process-wide runtime choice): "fp32" (everything FP32) or "bf16"
# (feature / context encoders, update block and mask head in BF16 autocast)
PRECISIONS = ("fp32", "bf16")
_PRECISION = "fp32"


def set_precision(precision: str) -> None:
    global _PRECISION
    if precision not in PRECISIONS:
        raise ValueError(f"flow precision must be one of {PRECISIONS}, got {precision!r}")
    _PRECISION = precision


MAX_LOOKUP_BATCH = 65535  # cuDNN grid sampler limit on the correlation lookup batch

SIZES = ("large",)


def _coords_grid(batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([x, y]).expand(batch, 2, height, width)


def _pyramid(base: torch.Tensor, levels: int) -> list[torch.Tensor]:
    if min(base.shape[-2:]) < 2**levels:
        raise ValueError("feature grid too small for the correlation pyramid")
    result = [base]
    for _ in range(1, levels):
        result.append(F.avg_pool2d(result[-1], 2, 2))
    return result


def _lookup(centroids_coords: torch.Tensor, pyramid: list[torch.Tensor], radius: int) -> torch.Tensor:
    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=centroids_coords.device)
    delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), dim=-1).view(1, side, side, 2)
    batch, _, height, width = centroids_coords.shape
    centroids = centroids_coords.permute(0, 2, 3, 1).reshape(batch * height * width, 1, 1, 2)
    indexed = []
    for corr_volume in pyramid:
        sampled = tv_raft.grid_sample(corr_volume, centroids + delta, align_corners=True, mode="bilinear")
        indexed.append(sampled.view(batch, height, width, -1))
        centroids = centroids / 2
    return torch.cat(indexed, dim=-1).permute(0, 3, 1, 2).contiguous()


class _CorrBlock(tv_raft.CorrBlock):
    """``index_pyramid`` with the lookup offsets created on the device (CUDA-graph safe)."""

    def index_pyramid(self, centroids_coords):
        return _lookup(centroids_coords, self.corr_pyramid, self.radius)


class _RAFT(tv_raft.RAFT):
    """torchvision RAFT returning only the final, upsampled flow; coordinate grids on the device."""

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(feature encoding, context encoding) of ``images`` ``[N, 3, H, W]`` (RAFT's input range), each a function
        of its own image (instance norm / frozen batch norm)."""
        amp = torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=_PRECISION == "bf16")
        with amp:
            return self.feature_encoder(images), self.context_encoder(images)

    def forward(self, image1, image2, num_flow_updates: int = 12, encoded=None):
        """``encoded``: the encodings (features of image1, features of image2, context of image1) computed
        beforehand (``encode``), in place of running the encoders here."""
        amp = torch.autocast(image1.device.type, dtype=torch.bfloat16, enabled=_PRECISION == "bf16")
        if encoded is None:
            with amp:
                features = self.feature_encoder(torch.cat([image1, image2], dim=0))
                context_out = self.context_encoder(image1)
            fmap1, fmap2 = torch.chunk(features.float(), chunks=2, dim=0)
        else:
            fmap1, fmap2, context_out = encoded
            fmap1, fmap2 = fmap1.float(), fmap2.float()
        h, w = fmap1.shape[-2:]
        volume = self.corr_block._compute_corr_volume(fmap1, fmap2).reshape(-1, 1, h, w)
        return self.refine(context_out, _pyramid(volume, self.corr_block.num_levels), num_flow_updates)

    def refine(self, context_out: torch.Tensor, pyramid: list[torch.Tensor], num_flow_updates: int):
        batch, _, height, width = context_out.shape
        amp = torch.autocast(context_out.device.type, dtype=torch.bfloat16, enabled=_PRECISION == "bf16")
        context_out = context_out.float()
        hidden_size = self.update_block.hidden_state_size
        hidden_state, context = torch.split(
            context_out, [hidden_size, context_out.shape[1] - hidden_size], dim=1
        )
        hidden_state, context = torch.tanh(hidden_state), F.relu(context)

        from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

        coords0 = _coords_grid(batch, height, width, context_out.device)
        fast = (
            not torch.is_grad_enabled()
            and context_out.is_cuda
            and triton_enabled()
            and _PRECISION == "bf16"
            and self.corr_block.radius == 4
            and len(pyramid) == 4
        )
        if fast and hidden_size == 128 and num_flow_updates > 0:
            from postprocessing.obssplat.core.models.flow.recurrence import parameters, recurrence

            ws, bs = parameters(self.update_block)
            hidden_state, coords1 = recurrence(
                hidden_state, context, coords0, pyramid, ws, bs, num_flow_updates
            )
        else:
            coords1 = coords0.clone()
            for _ in range(num_flow_updates):
                check_abort()
                coords1 = coords1.detach()  # as in RAFT: no gradient through the iteration chain
                corr_features = _lookup(coords1, pyramid, self.corr_block.radius)
                with amp:
                    hidden_state, delta_flow = self.update_block(
                        hidden_state, context, corr_features, coords1 - coords0
                    )
                coords1 = coords1 + delta_flow.float()
        with amp:
            up_mask = None if self.mask_predictor is None else self.mask_predictor(hidden_state)
        if fast and up_mask is not None:
            from postprocessing.obssplat.core.models.flow.upsampling import convex_flow

            return convex_flow(coords1 - coords0, up_mask)
        up_mask = None if up_mask is None else up_mask.float()
        return tv_raft.upsample_flow(flow=coords1 - coords0, up_mask=up_mask)


def load_raft(size: str = "large") -> _RAFT:
    """torchvision's RAFT-large with the patched forward and untrained weights (the ObsSplat
    weights file holds the trained ones)."""
    if size not in SIZES:
        raise ValueError(f"unknown RAFT size {size!r}; one of {SIZES}")
    model = tv_raft.raft_large(weights=None, progress=False)
    model.__class__ = _RAFT
    model.corr_block.__class__ = _CorrBlock
    return model


@dataclass
class ClipFlows:
    """Flows between consecutive frames of clips ``[B, T, 3, H, W]`` (LR px, (x, y)).

    ``fwd[:, i]``: frame i → i+1, defined on frame i (i = 0..T−2).
    ``bwd[:, i]``: frame i+1 → i, defined on frame i+1.
    """

    fwd: torch.Tensor  # [B, T-1, 2, H, W]
    bwd: torch.Tensor  # [B, T-1, 2, H, W]

    def forward_of(self, t: int) -> torch.Tensor:
        """f_t: t → t+1 on frame t."""
        return self.fwd[:, t]

    def backward_of(self, t: int) -> torch.Tensor:
        """f_t^b: t → t−1 on frame t."""
        return self.bwd[:, t - 1]


class RAFTFlow(nn.Module):
    """Bidirectional RAFT flows for all consecutive pairs of a clip."""

    def __init__(self, size: str = "large", iters: int = 12, max_pairs: int | None = None):
        super().__init__()
        self.raft = load_raft(size)
        self.iters = iters
        self.max_pairs = max_pairs  # chunk very long clips; None = one batch

    def pair_flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """Flow ``[N, 2, H, W]`` from ``image1`` to ``image2`` (``[N, 3, H, W]`` in [0, 1])."""
        height, width = image1.shape[-2:]
        pad = (0, max(-width % 8, MIN_SIZE - width), 0, max(-height % 8, MIN_SIZE - height))
        with torch.autocast(image1.device.type, enabled=False):
            images = F.pad(torch.cat([image1, image2]).float() * 2 - 1, pad, mode="replicate")
            image1, image2 = images.chunk(2)
            hp, wp = image1.shape[-2:]
            chunk = max(1, MAX_LOOKUP_BATCH // ((hp // 8) * (wp // 8)))
            chunk = min(chunk, self.max_pairs) if self.max_pairs else chunk
            flows = [
                self.raft(image1[i : i + chunk], image2[i : i + chunk], num_flow_updates=self.iters)
                for i in range(0, len(image1), chunk)
            ]
        return torch.cat(flows)[..., :height, :width]

    def _shared(self, frames: torch.Tensor, pad: tuple[int, int, int, int], intervals: int) -> ClipFlows:
        """A per-call batch of consecutive edges shares both endpoint encodings.

        The feature encoder uses per-image statistics, and the context encoder's batch norms are
        in eval mode. Pool *after* transposing the reverse base matrix: the pooled axis is the
        target lattice in both directions.
        """
        h, w = frames.shape[-2:]
        forward, backward = [], []
        with torch.autocast(frames.device.type, enabled=False):
            for clip in frames.unbind():
                f, b = [], []
                for i in range(0, len(clip) - 1, intervals):
                    images = F.pad(clip[i : i + intervals + 1].float() * 2 - 1, pad, mode="replicate")
                    with torch.autocast(frames.device.type, dtype=torch.bfloat16):
                        fmap = self.raft.feature_encoder(images)
                        ctx = self.raft.context_encoder(images)
                    _, c, hh, ww = fmap.shape
                    feats = fmap.float().flatten(2)
                    corr = torch.bmm(feats[:-1].transpose(1, 2), feats[1:]).div_(c**0.5)
                    level = torch.cat((corr, corr.transpose(1, 2))).reshape(-1, 1, hh, ww)
                    del corr, feats, fmap, images
                    pyramid = _pyramid(level, self.raft.corr_block.num_levels)
                    flow = self.raft.refine(torch.cat((ctx[:-1], ctx[1:])), pyramid, self.iters)
                    del level, pyramid, ctx
                    ff, bb = flow[..., :h, :w].chunk(2)
                    f.append(ff)
                    b.append(bb)
                forward.append(f[0] if len(f) == 1 else torch.cat(f))
                backward.append(b[0] if len(b) == 1 else torch.cat(b))
        return ClipFlows(torch.stack(forward), torch.stack(backward))

    def forward(self, frames: torch.Tensor) -> ClipFlows:
        batch, length = frames.shape[:2]
        if length < 2:
            raise ValueError("a clip needs at least two frames")
        if frames.is_cuda and not self.training and not torch.is_grad_enabled() and _PRECISION == "bf16":
            h, w = frames.shape[-2:]
            ph, pw = max(-h % 8, MIN_SIZE - h), max(-w % 8, MIN_SIZE - w)
            limit = MAX_LOOKUP_BATCH // (((h + ph) // 8) * ((w + pw) // 8))
            if self.max_pairs is not None:
                limit = min(limit, self.max_pairs)
            if limit >= 2:
                return self._shared(frames, (0, pw, 0, ph), limit // 2)
        if frames.device.type == "cpu" and not torch.is_grad_enabled():
            flows = self._clip_flows_shared(frames)
        else:
            first, second = frames[:, :-1].flatten(0, 1), frames[:, 1:].flatten(0, 1)
            flows = self.pair_flow(torch.cat([first, second]), torch.cat([second, first]))
        fwd, bwd = flows.unflatten(0, (2, batch, length - 1)).unbind(0)
        return ClipFlows(fwd=fwd, bwd=bwd)

    def _clip_flows_shared(self, frames: torch.Tensor) -> torch.Tensor:
        """``pair_flow`` of all consecutive pairs of ``frames [B, T, 3, H, W]`` in both directions (forward pairs,
        then backward), with every frame encoded once: the pairs' inputs repeat each frame up to four times
        (as image1 and image2, in both directions), and RAFT's feature and context encoders are per-image
        functions, so their encodings are gathered per pair instead of recomputed. The same values (CPU inference)."""
        batch, length, _, height, width = frames.shape
        pad = (0, max(-width % 8, MIN_SIZE - width), 0, max(-height % 8, MIN_SIZE - height))
        with torch.autocast(frames.device.type, enabled=False):
            images = F.pad(frames.flatten(0, 1).float() * 2 - 1, pad, mode="replicate")
            hp, wp = images.shape[-2:]
            features, context = self.raft.encode(images)
            index = torch.arange(batch * length, device=frames.device).view(batch, length)
            first, second = index[:, :-1].flatten(), index[:, 1:].flatten()
            index1, index2 = torch.cat([first, second]), torch.cat([second, first])
            chunk = max(1, MAX_LOOKUP_BATCH // ((hp // 8) * (wp // 8)))
            chunk = min(chunk, self.max_pairs) if self.max_pairs else chunk
            flows = []
            for i in range(0, len(index1), chunk):
                i1, i2 = index1[i : i + chunk], index2[i : i + chunk]
                encoded = (
                    features.index_select(0, i1),
                    features.index_select(0, i2),
                    context.index_select(0, i1),
                )
                shape = images[:1].expand(len(i1), -1, -1, -1)  # the images themselves are encoded already
                flows.append(self.raft(shape, shape, num_flow_updates=self.iters, encoded=encoded))
        return torch.cat(flows)[..., :height, :width]
