# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""RVRT encoder (Liang et al. 2022), width-parameterised, flows given from outside.

The recurrence: two rounds of backward + forward propagation over clips of two frames, with guided
deformable attention for alignment. Differences from the published model: no SpyNet (RAFT flows are
passed in), no upsampler (the output is a feature map, ``conv_before_upsampler`` maps to
``out_channels``), IART-style implicit alignment of the features fed to the offset network, and the
tanh approximation of GELU.

``RVRTEncoder`` is the ObsSplat-facing wrapper: frames ``[B, T, 3, H, W]`` in [0, 1] and
``ClipFlows`` → features ``[B, T, C, H, W]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from postprocessing.obssplat.core import advance, check_abort
from postprocessing.obssplat.core.history import video_history
from postprocessing.obssplat.core.models.encoders.iart_align import ImplicitWarp
from postprocessing.obssplat.core.models.encoders.rvrt.deform_attn import deform_attn, deform_attn_triton
from postprocessing.obssplat.core.models.encoders.rvrt.layers import Mlp, RSTBWithInputConv, flow_warp
from postprocessing.obssplat.core.models.flow.raft import ClipFlows
from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, triton_enabled

_plane_conv = None
if deform_attn_triton is not None:
    if gluon_supported():
        try:
            from postprocessing.obssplat.core.models.encoders.rvrt.branch_hopper import convolve as _plane_conv
        except (ImportError, AttributeError):  # Triton without Hopper im2col descriptors
            pass

    from postprocessing.obssplat.core.models.encoders.rvrt.branch_flows import branch_flows
    from postprocessing.obssplat.core.models.encoders.rvrt.guided_offset import offset_features
    from postprocessing.obssplat.core.models.encoders.rvrt.guided_sample import guided_alignment
    from postprocessing.obssplat.core.models.encoders.rvrt.shallow_input import shallow_input


def _get_plane_conv():
    global _plane_conv
    if not gluon_supported():
        return None
    if _plane_conv is None and deform_attn_triton is not None:
        try:
            from postprocessing.obssplat.core.models.encoders.rvrt.branch_hopper import convolve as _pc
        except (ImportError, AttributeError):
            return None
        _plane_conv = _pc
    return _plane_conv


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODULES = ("backward_1", "forward_1", "backward_2", "forward_2")
_batched_inputs = False
_iart_pair = None


def _bf16_cuda_infer(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


def _use_planes(x: torch.Tensor, cfg: RVRTConfig) -> bool:
    return (
        _batched_inputs
        and _get_plane_conv() is not None
        and _iart_pair is not None
        and triton_enabled()
        and cfg.align == "iart"
        and cfg.dim == 128
        and cfg.iart_heads == 4
        and cfg.clip == 2
        and x.is_cuda
        and (
            (capability := torch.cuda.get_device_capability(x.device))[0] == 9
            or capability in ((8, 0), (8, 6), (8, 9), (12, 0))
        )
        and x.dtype in (torch.float32, torch.bfloat16)
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    )


# Each plane orders frame pairs for its next alignment; reconstruction uses chronological order.
_REVERSED_PLANES = sum(int(name.startswith("backward")) << i for i, name in enumerate(MODULES))


def _copy_clip(dst: torch.Tensor, src: torch.Tensor, flip: bool) -> None:
    if flip:
        for j in range(src.shape[1]):
            dst[:, j].copy_(src[:, -1 - j])
    else:
        dst.copy_(src)


def set_paired_warps(on: bool) -> None:
    """Use the shared-projection IART kernel for supported CUDA inference shapes."""
    global _iart_pair
    if on:
        from postprocessing.obssplat.core.models.encoders.iart_triton import iart_pair

        _iart_pair = iart_pair
    else:
        _iart_pair = None


# CPU inference with batched inputs: each clip step convolves its own frames of the other branches' features
# (the same values; no stacked copies of the branches)
_per_clip_inputs = True


def set_batched_inputs(on: bool) -> None:
    """Propagation: the backbone input conv over the non-recurrent inputs for all clips at once
    (the same function up to the rounding of the split conv; off by default)."""
    global _batched_inputs
    _batched_inputs = bool(on)


@dataclass(frozen=True)
class RVRTConfig:
    dim: int = 90
    num_blocks: tuple[int, int, int] = (2, 4, 2)  # feat_extract, propagation backbones, reconstruction
    depths: tuple[int, int, int] = (2, 2, 2)
    heads: int = 6  # window attention
    window: tuple[int, int, int] = (2, 8, 8)
    mlp_ratio: float = 2.0
    gda_heads: int = 12  # guided deformable attention (on 2·dim projected channels)
    gda_groups: int = 12
    gda_window: tuple[int, int] = (3, 3)
    clip: int = 2
    max_residue: float = 10.0
    out_channels: int = 64
    gelu: str = "tanh"
    relpos: str = "per_head"  # "v3_shared": one bias shared by all heads
    align: str = "warp"  # features fed to the offset network: "warp" (bilinear, RVRT) or "iart" (implicit)
    iart_heads: int = 3


# ObsSplat's encoder: width 128, head dim 32, IART alignment
RVRT128_IART = RVRTConfig(dim=128, heads=4, gda_heads=8, gda_groups=16, align="iart", iart_heads=4)


class GuidedDeformAttn(nn.Module):
    """RVRT's guided deformable attention: flow-guided offsets + deformable attention over the clip."""

    def __init__(self, cfg: RVRTConfig):
        super().__init__()
        dim, clip = cfg.dim, cfg.clip
        taps = cfg.gda_window[0] * cfg.gda_window[1]
        self.cfg = cfg
        layers: list[nn.Module] = [nn.Conv2d(dim * (1 + clip) + clip * 2, 64, 1), nn.LeakyReLU(0.1)]
        for _ in range(4):
            layers += [nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1)]
        layers.append(nn.Conv2d(64, clip * cfg.gda_groups * taps * 2, 1))
        self.conv_offset = nn.Sequential(*layers)
        nn.init.zeros_(self.conv_offset[-1].weight)
        nn.init.zeros_(self.conv_offset[-1].bias)
        self.proj_q = nn.Linear(dim, 2 * dim)
        self.proj_k = nn.Linear(dim, 2 * dim)
        self.proj_v = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(2 * dim, dim)
        self.mlp = Mlp(dim, 2 * dim, dim, gelu=cfg.gelu)
        if cfg.align not in ("warp", "iart"):
            raise ValueError(f"align must be 'warp' or 'iart', got {cfg.align!r}")
        self.implicit = ImplicitWarp(dim, cfg.iart_heads) if cfg.align == "iart" else None

    def align(self, feat: torch.Tensor, target: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """``feat`` (``[n, clip, h, w, C]``) aligned frame by frame to ``target`` along ``flow``."""
        if self.implicit is None:
            return flow_warp(feat.flatten(0, 1), flow.flatten(0, 1)).view_as(feat).to(feat.dtype)
        out = self.implicit(feat.flatten(0, 1), target.flatten(0, 1), flow.flatten(0, 1))
        return out.view(*feat.shape[:-1], out.shape[-1])

    def offset_inputs_reference(
        self, feat: torch.Tensor, target: torch.Tensor, flow1: torch.Tensor, flow2: torch.Tensor
    ) -> torch.Tensor:
        """Inputs of the offset convolution, using unfactored PyTorch source alignments."""
        first = self.align(feat, target, flow1)
        second = self.align(feat.flip(1), target, flow2)
        return torch.cat([target, first, second, flow1.to(target.dtype), flow2.to(target.dtype)], dim=-1)

    def offset_inputs(
        self, feat: torch.Tensor, target: torch.Tensor, flow1: torch.Tensor, flow2: torch.Tensor
    ) -> torch.Tensor:
        m = self.implicit
        if (
            _iart_pair is not None
            and triton_enabled()
            and m is not None
            and m.window == 2
            and m.dim == 128
            and m.pe_dim == 32
            and m.heads == 4
            and feat.is_cuda
            and not torch.is_grad_enabled()
            and feat.dtype in (torch.float32, torch.bfloat16)
            and target.dtype in (torch.float32, torch.bfloat16)
            and flow1.dtype == flow2.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            return _iart_pair(
                feat,
                target,
                flow1,
                flow2,
                m.patch_encoding,
                m.q.weight,
                m.q.bias,
                m.k.weight,
                m.k.bias,
                m.v.weight,
                m.v.bias,
                m.heads,
                aligned=torch.cuda.get_device_capability(feat.device) in ((8, 0), (8, 6), (8, 9), (12, 0)),
            )
        return self.offset_inputs_reference(feat, target, flow1, flow2)

    def forward(
        self, q, k, v, warped: list[torch.Tensor] | None, flows: list[torch.Tensor], return_flows: bool
    ):
        """``q, k, v [n, clip, h, w, C]``; ``warped`` 2 × ``[n, clip, h, w, C]``; ``flows`` 2 × ``[n, clip, h, w, 2]``."""
        n, clip, h, w, _ = q.shape
        x = (
            self.offset_inputs(v, q, flows[0], flows[1])
            if warped is None
            else torch.cat([q, *warped, *(f.to(q.dtype) for f in flows)], -1)
        )
        x = x.reshape(n * clip, h, w, -1)
        if (
            q.is_cuda
            and triton_enabled()
            and not torch.is_grad_enabled()
            and deform_attn_triton is not None
            and all(x.is_contiguous() for x in (q, k, v))
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and flows[0].dtype == flows[1].dtype == torch.float32
            and clip == 2
            and self.cfg.gda_window == (3, 3)
            and self.cfg.gda_groups == 2 * self.cfg.gda_heads
            and self.cfg.gelu == "tanh"
            and self.cfg.dim == 128
            and self.cfg.gda_heads == 8
        ):
            convs = [self.conv_offset[i] for i in range(0, len(self.conv_offset), 2)]
            # Drop the wide IART input before projecting the three attention operands.
            hidden = offset_features(x, [m.weight for m in convs[:-1]], [m.bias for m in convs[:-1]])
            del x
            stages = (convs[-1], self.proj_q, self.proj_k, self.proj_v, self.proj, self.mlp.fc1, self.mlp.fc2)
            out, mean1, mean2 = guided_alignment(
                hidden.reshape(n, clip, h, w, 64),
                q,
                k,
                v,
                flows[0],
                flows[1],
                [layer.weight for layer in stages],
                [layer.bias for layer in stages],
                self.cfg.max_residue,
                return_flows,
            )
            return (out, mean1, mean2) if return_flows else out
        offset = self.conv_offset(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(n, clip, h, w, -1)
        with torch.autocast(q.device.type, enabled=False):  # offsets are sampling positions: FP32
            offset1, offset2 = (self.cfg.max_residue * torch.tanh(offset.float())).chunk(2, -1)
            repeats = offset1.shape[-1] // 2
            offset1 = offset1 + flows[0].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset2 = offset2 + flows[1].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset = torch.cat([offset1, offset2], -1).reshape(n * clip, h, w, -1).permute(0, 3, 1, 2)

        channels = 2 * self.cfg.dim
        query = self.proj_q(q).reshape(n * clip, h, w, channels).permute(0, 3, 1, 2).unsqueeze(1)
        kv = torch.cat([self.proj_k(k), self.proj_v(v)], -1).permute(0, 1, 4, 2, 3)
        out = deform_attn(
            query,
            kv,
            offset,
            self.cfg.gda_window,
            self.cfg.gda_heads,
            self.cfg.gda_groups,
            clip,
        )
        out = self.proj(out.squeeze(1).permute(0, 2, 3, 1).reshape(n, clip, h, w, channels))
        out = self.mlp(out, residual=out)
        if not return_flows:
            return out
        mean = [o.reshape(n, clip, h, w, -1, 2).mean(-2).flip(-1) for o in (offset1, offset2)]
        return out, mean[0], mean[1]


class RVRT(nn.Module):
    """RVRT feature encoder on channels-last tensors (see module docstring)."""

    def __init__(self, cfg: RVRTConfig = RVRT128_IART):
        super().__init__()
        self.cfg = cfg
        self.stream_history = False
        dim, win = cfg.dim, cfg.window
        stage = {
            "depth": cfg.depths[0],
            "heads": cfg.heads,
            "mlp_ratio": cfg.mlp_ratio,
            "gelu": cfg.gelu,
            "relpos": cfg.relpos,
        }
        self.feat_extract = RSTBWithInputConv(3, dim, cfg.num_blocks[0], window=(1, win[1], win[2]), **stage)
        self.deform_align = nn.ModuleDict({m: GuidedDeformAttn(cfg) for m in MODULES})
        stage["depth"] = cfg.depths[1]
        self.backbone = nn.ModuleDict(
            {
                m: RSTBWithInputConv((2 + i) * dim, dim, cfg.num_blocks[1], window=win, **stage)
                for i, m in enumerate(MODULES)
            }
        )
        stage["depth"] = cfg.depths[2]
        self.reconstruction = RSTBWithInputConv(
            5 * dim, dim, cfg.num_blocks[2], window=(1, win[1], win[2]), **stage
        )
        self.conv_before_upsampler = nn.Conv2d(dim, cfg.out_channels, 1)

    def shallow_features(self, lqs: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        """The shallow extractor's features ``[B, T, H, W, dim]``: a function of each frame alone (per-frame
        convolution, windows of one frame, per-token norms)."""
        if _bf16_cuda_infer(lqs) and lqs.shape[1] > self.cfg.clip:
            return self.shallow_clips(lqs, lambda s: (lqs[:, s], None if extra is None else extra[:, s]))
        if extra is None:
            return self.feat_extract(lqs)
        return self.feat_extract.body(self.feat_extract.conv_in(lqs), input_delta=extra)

    def shallow_clips(self, grid, inputs, *, separate=False):
        # Only the shallow extractor has independent input frames. Its window
        # projections and FFNs can run a frame at a time under memory pressure.
        from shared import attention_kit
        from shared.kernels import ops

        b, t, h, w = grid.shape[:4]
        step = self.cfg.clip
        # In BF16 feature maps, the unfused path holds the RGB and exposure
        # convolutions, residuals, FP32 norms, projected QKV and window output.
        pair_bytes = b * step * h * w * self.cfg.dim * torch.bfloat16.itemsize
        # Keep small pairs on the same GEMM row boundaries as Mlp.forward.
        expanded_bytes = int(self.cfg.dim * self.cfg.mlp_ratio) * torch.float32.itemsize
        if (t <= 2 * step and ops.mlp_chunk_rows(step * h * w, expanded_bytes, grid.device) <= h * w) or (
            attention_kit.chunking_needed(grid.device, 16 * pair_bytes, ("obssplat_shallow", grid.device, grid.shape))
        ):
            step = 1
        # A view into one large buffer keeps even reconstructed pairs alive.
        # Keep independent pairs when the final pass can consume them in order.
        pairs = [] if separate and step == self.cfg.clip and t > step else None
        out = None if t == step or pairs is not None else grid.new_empty((b, t, h, w, self.cfg.dim), dtype=torch.bfloat16)
        prepared = self.feat_extract.prepare_windows((step, h, w))
        for start in range(0, t, step):
            check_abort()
            s = slice(start, start + step)
            lqs, delta = inputs(s)
            prep = prepared if lqs.shape[1] == step else None
            result = self.feat_extract.body(
                self.feat_extract.conv_in(lqs), input_delta=delta, prepared=prep, bf16_output=True
            )
            if pairs is not None:
                pairs.append(result)
            elif out is None:
                return result
            else:
                out[:, s] = result
            del result, lqs, delta
        return pairs if pairs is not None else out

    def propagate(
        self,
        feats: dict,
        flows: torch.Tensor,
        name: str,
        updated: dict,
        planes: torch.Tensor | None = None,
        keep: bool = True,
        consume=None,
        history=None,
    ) -> None:
        """Propagate in traversal order; retain chronological intermediates when requested.

        The optional BF16 plane bank is private to this encoder call. It holds only inputs
        to BF16 projections, never FP32 geometry or unfinished residual sums.
        """
        clip = self.cfg.clip
        t = flows.shape[1]
        backward = name.startswith("backward")
        flow_idx = list(range(t + 1))[::-1] if backward else list(range(-1, t))
        clip_idx = list(range((t + 1) // clip))
        if backward:
            clip_idx = clip_idx[::-1]
        first_round = name.endswith("_1")
        if first_round:
            updated[f"{name}_n1"], updated[f"{name}_n2"] = [], []

        def frames(x):
            return x.flip(1) if backward else x

        keys = [k for k in feats if k != name]
        last = keys[-1]
        plane = len(keys)
        cuda_per_clip = planes is None and _batched_inputs and _bf16_cuda_infer(feats[last][0])
        if planes is not None:

            def clips(i):
                return planes[i].unflatten(0, (-1, len(clip_idx), clip)).unbind(1)

            previous, output = clips(plane - 1), clips(plane)
            sample = previous[0]
            feat_prop = None
        else:
            sample = feats[last][0]
            feat_prop = None if cuda_per_clip else torch.zeros_like(sample)
        backbone = self.backbone[name]
        fixed = None
        prepared = None
        per_clip = False
        channels = 0
        if _batched_inputs:
            # the backbone's input conv over the other branches' features does not depend on the
            # recurrence: all clips at once (one conv over B·T frames instead of one per clip step);
            # the step adds the conv of feat_prop (the last input channels)
            n_clips = len(clip_idx)
            if planes is not None:
                conv = backbone.conv
                c = len(keys) * sample.shape[-1]
                plane_conv = _get_plane_conv()
                fixed = plane_conv(
                    planes[: len(keys)],
                    conv.weight[:, :c],
                    conv.bias,
                    clip,
                    _REVERSED_PLANES ^ (-1 if backward else 0),
                )
                fixed = fixed.unflatten(0, (-1, n_clips, clip))
            else:
                channels = len(keys) * sample.shape[-1] if cuda_per_clip else sum(feats[k][0].shape[-1] for k in keys)
                per_clip = cuda_per_clip or (
                    _per_clip_inputs and sample.device.type == "cpu" and not torch.is_grad_enabled()
                )
                if not per_clip:
                    other = [frames(torch.stack(feats[k], 1).flatten(0, 1)) for k in keys]
                    fixed = backbone.conv_in(other, 0, channels).unflatten(0, (-1, n_clips))
                    del other
            prepared = backbone.prepare_windows(tuple(sample.shape[1:4]))
        recurrent_weight = None
        if planes is not None and len(clip_idx) > 1:
            # The last filter slice is the same for every recurrent step in this branch.
            recurrent_weight = backbone.conv.weight[:, -sample.shape[-1] :].to(
                dtype=torch.bfloat16, memory_format=torch.channels_last
            )
        initial_flows = None
        if planes is not None and first_round and flows.dtype == torch.float32 and len(clip_idx) > 1:
            initial_flows = branch_flows(flows, backward)
        del sample
        for i, idx in enumerate(clip_idx):
            check_abort()
            # Only the preceding branch participates in alignment. Start both
            # older branches' uploads before alignment needs the compute stream.
            reads = []
            if history is not None:
                for pos, k in enumerate(keys[1:-1], 1):
                    record = feats[k][idx]
                    if not torch.is_tensor(record):
                        record.prefetch()
                        reads.append((pos, record))
            if i > 0:
                if initial_flows is not None:
                    flow_n1, flow_n2 = initial_flows[0][i - 1], initial_flows[1][i - 1]
                elif first_round:
                    f01, f12, f23 = (flows[:, flow_idx[clip * i + j]] for j in (-1, 0, 1))
                    f02 = f12 + flow_warp(f01, f12)
                    f13 = f23 + flow_warp(f12, f23)
                    f03 = f23 + flow_warp(f02, f23)
                    flow_n1, flow_n2 = torch.stack([f02, f13], 1), torch.stack([f12, f03], 1)
                else:
                    first = name.replace("_2", "_1")
                    flow_n1, flow_n2 = updated[f"{first}_n1"][i - 1], updated[f"{first}_n2"][i - 1]
                if planes is not None:
                    # Both the offset network and Q/K projections consume these inputs in BF16.
                    feat_q, feat_k = previous[idx].contiguous(), previous[clip_idx[i - 1]].contiguous()
                elif cuda_per_clip:
                    # Alignment is equivariant to reversing both frames. Keep
                    # Q, K and the recurrence chronological, reverse the small
                    # flow fields once, and reuse that order in round two.
                    feat_q, feat_k = feats[last][idx], feats[last][clip_idx[i - 1]]
                    if backward and first_round:
                        flow_n1, flow_n2 = frames(flow_n1), frames(flow_n2)
                else:
                    feat_q = frames(feats[last][idx])
                    feat_k = frames(feats[last][clip_idx[i - 1]])
                if history is not None and name in ("forward_1", "backward_2"):
                    # Alignment and the save stream can read the previous pair
                    # together. Keep the end pair for the first reverse step.
                    record = history.new_record()
                    record.write(feat_k)
                    feats[last][clip_idx[i - 1]] = record
                align = self.deform_align[name]
                if first_round:
                    feat_prop, flow_n1, flow_n2 = align(
                        feat_q, feat_k, feat_prop, None, [flow_n1, flow_n2], True
                    )
                    updated[f"{name}_n1"].append(flow_n1)
                    updated[f"{name}_n2"].append(flow_n2)
                else:
                    feat_prop = align(feat_q, feat_k, feat_prop, None, [flow_n1, flow_n2], False)
                del feat_q, feat_k
                if consume is not None:
                    feats[last][clip_idx[i - 1]] = None
            if per_clip:
                parts = [feats[k][idx] for k in keys]
                if cuda_per_clip:
                    for pos, record in reads:
                        parts[pos] = record.read()
                    x = frames(backbone.conv_in(parts, 0, channels))
                    if consume is None:
                        del parts
                        for _, record in reads:
                            record.end(0)
                    if feat_prop is None:
                        feat_prop = backbone.body(x, prepared=prepared, bf16_output=not keep, consume_inputs=True)
                    else:
                        feat_prop = frames(feat_prop)
                        c_prop = feat_prop.shape[-1]
                        rec = backbone.conv_in(
                            feat_prop, backbone.conv.in_channels - c_prop, c_prop, bias=False
                        )
                        feat_prop = backbone.body(
                            x,
                            input_delta=rec,
                            post=feat_prop,
                            prepared=prepared,
                            bf16_output=not keep,
                            consume_inputs=True,
                        )
                        del rec
                    feat_prop = frames(feat_prop)
                    del x
                else:
                    x = frames(backbone.conv_in(parts, 0, channels))
                    # At the first step both the bias-free recurrent convolution
                    # and the outer residual of the zero initial state are zero.
                    if feat_prop is not None:
                        c_prop = feat_prop.shape[-1]
                        x = backbone.conv_in(
                            feat_prop, backbone.conv.in_channels - c_prop, c_prop, bias=False, residual=x
                        )
                    feat_prop = backbone.body(x, residual=feat_prop)
            elif feat_prop is None:
                feat_prop = backbone.body(fixed[:, idx], prepared=prepared, bf16_output=not keep)
            elif fixed is not None:
                c_prop = feat_prop.shape[-1]
                if planes is not None and feat_prop.dtype == torch.bfloat16 and feat_prop.is_contiguous():
                    plane_conv = _get_plane_conv()
                    rec = plane_conv(
                        feat_prop.flatten(0, 1).unsqueeze(0),
                        recurrent_weight,
                        None,
                        clip,
                        0,
                    ).view_as(feat_prop)
                    feat_prop = backbone.body(
                        fixed[:, idx],
                        input_delta=rec,
                        post=feat_prop,
                        prepared=prepared,
                        bf16_output=not keep,
                    )
                elif feat_prop.device.type == "cpu":
                    x = backbone.conv_in(
                        feat_prop,
                        backbone.conv.in_channels - c_prop,
                        c_prop,
                        bias=False,
                        residual=fixed[:, idx],
                    )
                    feat_prop = backbone.body(x, residual=feat_prop)
                else:
                    rec = backbone.conv_in(feat_prop, backbone.conv.in_channels - c_prop, c_prop, bias=False)
                    feat_prop = backbone.body(
                        fixed[:, idx],
                        input_delta=rec,
                        post=feat_prop,
                        prepared=prepared,
                        bf16_output=planes is not None and not keep,
                    )
            else:
                inputs = [frames(feats[k][idx]) for k in keys] + [feat_prop]
                feat_prop = feat_prop + backbone(torch.cat(inputs, -1))
            if planes is not None:
                _copy_clip(output[idx], feat_prop, backward != bool(_REVERSED_PLANES >> plane & 1))
            if consume is not None:
                # The next alignment still reads the preceding branch's current pair.
                if not cuda_per_clip:
                    parts = [feats[k][idx] for k in keys]
                consume(parts + [feat_prop])
                del parts
                for _, record in reads:
                    record.end(0)
                for k in keys[:-1]:
                    feats[k][idx] = None
            elif planes is None or keep:
                feats[name].append(feat_prop)
            advance("Encoding Frame Pairs")
        if backward and (planes is None or keep):
            # Restore chronological order one pair at a time without duplicating a branch.
            pairs = feats[name]
            pairs.reverse()
            if not cuda_per_clip:
                for i in range(len(pairs)):
                    pairs[i] = pairs[i].flip(1)

    def forward(
        self,
        lqs: torch.Tensor,
        flows_backward: torch.Tensor,
        flows_forward: torch.Tensor,
        intermediates: bool = False,
        extra: torch.Tensor | None = None,
        shallow: torch.Tensor | list[torch.Tensor] | None = None,
        frames: tuple[int, int] | None = None,
    ):
        """``lqs [B, T, H, W, 3]`` (normalised), flows ``[B, T−1, H, W, 2]``:
        ``flows_backward[:, i]``: frame i → i+1 (on i); ``flows_forward[:, i]``: frame i+1 → i (on i+1).
        ``extra [B, T, H, W, dim]`` is added to the output of the shallow extractor's input conv
        (conditioning inputs). ``shallow``: precomputed shallow features, either one tensor or a disposable
        list of separate pairs consumed during reconstruction.
        ``frames`` = [f0, f1): only these frames' outputs are needed; the reconstruction then runs on them only
        and the other frames' outputs are zeros. Returns ``[B, T, H, W, out_channels]`` (and the per-branch
        features if ``intermediates``)."""
        t = lqs.shape[1]
        if t % self.cfg.clip:
            raise ValueError(f"T = {t} must be a multiple of the clip size {self.cfg.clip}")
        if shallow is None:
            shallow = self.shallow_features(lqs, extra)
        return self._from_shallow(shallow, flows_backward, flows_forward, intermediates, frames=frames)

    def _from_shallow(
        self,
        shallow: torch.Tensor | list[torch.Tensor],
        flows_backward: torch.Tensor,
        flows_forward: torch.Tensor,
        intermediates: bool = False,
        frames: tuple[int, int] | None = None,
        reconstruct: tuple[int, int] | None = None,
    ):
        paired = isinstance(shallow, list)
        if paired:
            b, clip, h, w, _ = shallow[0].shape
            t = clip * len(shallow)
        else:
            b, t, h, w, _ = shallow.shape
        if reconstruct is not None:
            first, stop = reconstruct
            d = self.cfg.clip
            if not (
                b == 1
                and 0 <= first < stop <= t
                and first % d == stop % d == 0
                and not intermediates
                and frames is None
                and not paired
                and _use_planes(shallow, self.cfg)
            ):
                raise ValueError("expected a pair-aligned reconstruction range in a single plane bank")
        feats = {"shallow": shallow if paired else list(shallow.split(self.cfg.clip, dim=1))}
        planes = None
        # Partial reconstruction below needs chronological feature lists.
        if not paired and frames is None and _use_planes(shallow, self.cfg):
            planes = shallow.new_empty((1 + len(MODULES), b * t, h, w, 128), dtype=torch.bfloat16)
            # Copy all shallow clips together, reversing the within-clip frame order.
            d = self.cfg.clip
            _copy_clip(planes[0].view(-1, d, h, w, 128), shallow.reshape(-1, d, h, w, 128), True)
            if not intermediates:
                feats["shallow"].clear()
                del shallow
        # Without the plane bank, reconstruct each terminal pair as soon as it is
        # available. No later pass needs the five full-resolution feature streams.
        consume = None
        if planes is None and frames is None and not intermediates and _bf16_cuda_infer(feats["shallow"][0]):
            clip = self.cfg.clip
            # Reconstruction has no temporal dependencies. On short clips
            # the five-way concatenation itself can set the peak.
            prepared_rec = self.reconstruction.prepare_windows((1, h, w))
            reconstructed = []

            def consume(parts):
                # The first pair still has all branches live. The later
                # pairs reuse the space their predecessors have freed.
                step = 1 if t <= 2 * clip or not reconstructed else clip
                for start in range(0, clip, step):
                    check_abort()
                    inputs = parts if step == clip else [p[:, start:start + step] for p in parts]
                    inp = self.reconstruction.conv_in(inputs)
                    hr = self.reconstruction.body(inp, prepared=prepared_rec, bf16_output=True, consume_inputs=True)
                    y = self.conv_before_upsampler(hr.reshape(b * step, h, w, -1).permute(0, 3, 1, 2))
                    reconstructed.append(F.leaky_relu_(y, 0.1).permute(0, 2, 3, 1).reshape(b, step, h, w, -1))
                    del inp, hr, y

        updated: dict = {}
        with video_history() as video:
            history = None
            if self.stream_history and consume is not None and _batched_inputs and t > 2 * self.cfg.clip:
                history = video
                history.start_tile(self, feats["shallow"][0].nbytes, 2 * (t // self.cfg.clip - 1))
            for name in MODULES:
                feats[name] = []
                flow = flows_backward if name.startswith("backward") else flows_forward
                bank = planes
                if reconstruct is not None and name == "forward_2":
                    # Only the terminal pass is causal with no later backward
                    # consumer. Keep its entire prefix, but no updates after
                    # the last reconstructed pair can contribute to an output.
                    stop = reconstruct[1]
                    flow = flow[:, : stop - 1]
                    bank = planes[:, :stop]
                self.propagate(feats, flow, name, updated, bank, intermediates,
                               consume if name == "forward_2" else None, history)
                if name.endswith("_2"):
                    first = name.replace("_2", "_1")
                    del updated[f"{first}_n1"], updated[f"{first}_n2"]
        if consume is not None:
            return torch.cat(reconstructed, dim=1)
        if planes is not None and frames is None:
            if reconstruct is not None:
                # Propagation above still consumes the full window. Reconstruction
                # has temporal depth one; preserve pair boundaries for the bank.
                first, stop = reconstruct
                planes = planes[:, first:stop]
                t = stop - first
            conv = self.reconstruction.conv
            plane_conv = _get_plane_conv()
            inputs = plane_conv(planes, conv.weight, conv.bias, self.cfg.clip, _REVERSED_PLANES)
            hr = self.reconstruction.body(inputs.unflatten(0, (b, t)), bf16_output=True)
            if intermediates:
                stacked = {k: torch.cat(v, 1) for k, v in feats.items()}
            head = self.conv_before_upsampler
            if (
                triton_enabled()
                and torch.cuda.get_device_capability(hr.device) in ((8, 0), (8, 6), (8, 9))
                and hr.dtype == torch.bfloat16
                and hr.is_contiguous()
                and head.weight.shape == (64, 128, 1, 1)
                and head.bias is not None
                and head.weight.dtype == head.bias.dtype == torch.float32
            ):
                from postprocessing.obssplat.core.models.encoders.rvrt.guided_offset import frame_features

                out = frame_features(hr.flatten(0, 1), head.weight, head.bias).view(b, t, h, w, 64)
            else:
                out = head(hr.reshape(b * t, h, w, -1).permute(0, 3, 1, 2))
                out = F.leaky_relu(out, 0.1).permute(0, 2, 3, 1).reshape(b, t, h, w, -1)
            return (out, stacked) if intermediates else out
        f0, f1 = (0, t) if frames is None else frames
        n = f1 - f0
        if intermediates or n == t:
            stacked = {k: torch.cat(v, 1) for k, v in feats.items()}
            parts = [p[:, f0:f1] for p in stacked.values()] if n != t else list(stacked.values())
        else:  # only the clips holding the needed frames
            clip = self.cfg.clip
            c0, c1 = f0 // clip, -(-f1 // clip)
            parts = [torch.cat(v[c0:c1], 1)[:, f0 - c0 * clip : f1 - c0 * clip] for v in feats.values()]
        inputs = self.reconstruction.conv_in(parts)
        hr = self.reconstruction.body(inputs)
        conv = self.conv_before_upsampler
        x = hr.reshape(b * n, h, w, -1).permute(0, 3, 1, 2)
        out = F.leaky_relu(conv(x), 0.1)
        out = out.permute(0, 2, 3, 1).reshape(b, n, h, w, -1)
        if n != t:
            full = out.new_zeros(b, t, *out.shape[2:])
            full[:, f0:f1] = out
            out = full
        return (out, stacked) if intermediates else out


class RVRTEncoder(nn.Module):
    """Frames ``[B, T, 3, H, W]`` in [0, 1] + ``ClipFlows`` → features ``[B, T, C, H, W]``.

    Input is standardised with ImageNet statistics (as V3, Becker et al. 2025). Odd T is padded by repeating the last
    frame (zero flow to it) and cropped back.
    """

    def __init__(self, cfg: RVRTConfig = RVRT128_IART, cond_channels: int = 0):
        super().__init__()
        self.rvrt = RVRT(cfg)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD), persistent=False)
        # conditioning maps (exposure) next to the frames: the input conv extended by
        # zero-initialised channels, so the encoder starts as without them
        self.cond_in = None
        if cond_channels:
            self.cond_in = nn.Conv2d(cond_channels, cfg.dim, 3, padding=1)
            nn.init.zeros_(self.cond_in.weight)
            nn.init.zeros_(self.cond_in.bias)

    @property
    def out_channels(self) -> int:
        return self.rvrt.cfg.out_channels

    def set_grad_checkpoint(self, enabled: bool) -> None:
        """Enables or disables activation checkpointing on every RSTB stage during training."""
        for stage in (self.rvrt.feat_extract, *self.rvrt.backbone.values(), self.rvrt.reconstruction):
            stage.grad_checkpoint = bool(enabled)

    def _inputs(
        self, frames: torch.Tensor, cond: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(standardised frames ``[B, T, H, W, 3]``, conditioning added to the shallow input conv or None)."""
        b, t = frames.shape[:2]
        lqs = (frames.permute(0, 1, 3, 4, 2) - self.mean) / self.std
        extra = None
        if self.cond_in is not None:
            if cond is None:
                raise ValueError("this encoder takes conditioning maps")
            extra = (
                self.cond_in(cond.flatten(0, 1).to(frames.dtype)).unflatten(0, (b, t)).permute(0, 1, 3, 4, 2)
            )
        return lqs, extra

    def _can_fuse_shallow(self, frames: torch.Tensor, cond: torch.Tensor | None) -> bool:
        return (
            self.cond_in is not None
            and self.cond_in.in_channels == 2
            and cond is not None
            and frames.dtype == cond.dtype == self.mean.dtype == self.std.dtype == torch.float32
            and self.rvrt.feat_extract.conv.weight.dtype == self.cond_in.weight.dtype == torch.float32
            and _use_planes(frames, self.rvrt.cfg)
        )

    def _conditioned_shallow(self, frames: torch.Tensor, cond: torch.Tensor, pad: int) -> torch.Tensor:
        """Fused per-frame shallow features, with optional duplicate padding."""
        conv = self.rvrt.feat_extract.conv
        inputs = shallow_input(
            frames,
            cond,
            self.mean,
            self.std,
            conv.weight,
            conv.bias,
            self.cond_in.weight,
            self.cond_in.bias,
            pad,
        )
        return self.rvrt.feat_extract.body(inputs, bf16_output=True)

    def shallow(self, frames: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """The shallow features ``[B, T, H, W, dim]`` of ``frames [B, T, 3, H, W]``: each frame's are a function of
        that frame (and its conditioning) alone, so they can be computed for any subset of a clip's frames."""
        return self.rvrt.shallow_features(*self._inputs(frames, cond))

    def forward(
        self,
        frames: torch.Tensor,
        flows: ClipFlows,
        cond: torch.Tensor | None = None,
        shallow: torch.Tensor | None = None,
        needed: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """``cond [B, T, C_cond, H, W]``: the conditioning maps (requires ``cond_channels``). ``shallow``: the frames'
        shallow features (``shallow``) computed beforehand, else computed here. ``needed`` = [f0, f1): only these
        frames' features are needed (the others are zeros; see ``RVRT.forward``)."""
        b, t = frames.shape[:2]
        flows_backward, flows_forward = (f.permute(0, 1, 3, 4, 2) for f in (flows.fwd, flows.bwd))
        pad = -t % self.rvrt.cfg.clip
        if pad:
            zeros = flows_backward.new_zeros(b, pad, *flows_backward.shape[2:])
            flows_backward, flows_forward = (
                torch.cat([flows_backward, zeros], 1),
                torch.cat([flows_forward, zeros], 1),
            )
        if shallow is None and needed is None and self._can_fuse_shallow(frames, cond):
            shallow_out = self._conditioned_shallow(frames, cond, pad)
            out = self.rvrt._from_shallow(shallow_out, flows_backward, flows_forward)[:, :t]
            return out.permute(0, 1, 4, 2, 3)

        def padded(x):
            return torch.cat([x, x[:, -1:].expand(-1, pad, -1, -1, -1)], 1)

        def inputs(s):
            if s.start >= t:
                s = slice(t - 1, t)
            rgb, exposure = self._inputs(frames[:, s], None if cond is None else cond[:, s])
            if pad and s.stop > t:
                return padded(rgb), None if exposure is None else padded(exposure)
            if pad and exposure is not None:
                # Padding originally concatenated the full window in THWC
                # order. Its layout selects the fused window kernel.
                exposure = exposure.contiguous()
            return rgb, exposure

        lqs = frames.permute(0, 1, 3, 4, 2)
        if pad:
            lqs = padded(lqs)
        if shallow is not None:
            if pad:
                shallow = padded(shallow)
        elif _bf16_cuda_infer(frames):
            # The single-pair case also feeds only BF16 convolutions. Leaving
            # it in FP32 promotes all five inputs before autocast copies them.
            separate = needed is None and _batched_inputs and not _use_planes(frames, self.rvrt.cfg)
            shallow = self.rvrt.shallow_clips(lqs, inputs, separate=separate)
        else:
            shallow = self.rvrt.shallow_features(*inputs(slice(0, t + pad)))
        out = self.rvrt(lqs, flows_backward, flows_forward, shallow=shallow, frames=needed)[:, :t]
        return out.permute(0, 1, 4, 2, 3)
