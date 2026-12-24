# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""ObsSplat end to end.

encode (once per clip):
  RAFT flows → RVRT + IART encoder features Y → motion head for both directions of every frame
  (shared weights; trajectory coefficients, visibility logit spline, importance) → consistency
  weights → payload (+ raw RGB, + forward-backward consistency error).
render (per output frame t + τ, batched):
  sources t (forward, τ) and t + 1 (backward, 1 − τ) → per-source normalised splat on the ×4 grid →
  set fusion (+ RGB base) → S2D decoder → RGB base + residual → optional learned scale head (s > 4).

Geometry, weights, splat and the RGB output are FP32 outside autocast; heads, encoder, fusion and
decoder run in BF16 under autocast.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from postprocessing.obssplat.core import advance, check_abort
from postprocessing.obssplat.core.models.clip_model import ClipModel, WindowShare, flat_targets
from postprocessing.obssplat.core.models.config import EXPOSURE_COND_CHANNELS, ObsSplatConfig
from postprocessing.obssplat.core.models.decoders.s2d import S2DDecoder
from postprocessing.obssplat.core.models.decoders.scale_head import ScaleHead
from postprocessing.obssplat.core.models.encoders.rvrt import model as rvrt
from postprocessing.obssplat.core.models.flow.raft import ClipFlows, RAFTFlow
from postprocessing.obssplat.core.models.fusion import SetFusion
from postprocessing.obssplat.core.models.motion.bspline import ResidualBSpline
from postprocessing.obssplat.core.models.motion.trajectory import Trajectory, displacement_at, pixel_grid
from postprocessing.obssplat.core.models.motion.trajectory_head import MotionHead, backward_inputs, direction_inputs
from postprocessing.obssplat.core.models.payload import PayloadHead
from postprocessing.obssplat.core.models.splat import reference as splat
from postprocessing.obssplat.core.models.visibility import Visibility

ENCODERS = {"rvrt128_iart": rvrt.RVRT128_IART}


@dataclass
class Direction:
    """Per-frame trajectory and weights of one direction, frames flattened to ``B·T``."""

    traj: Trajectory  # flow [BT, 2, H, W], coeffs [BT, 2, H, W, K], flow_back
    vis: torch.Tensor  # [BT, H, W, K_v]
    z: torch.Tensor  # [BT, H, W]
    c: torch.Tensor  # [BT, H, W]
    err: torch.Tensor  # [BT, 1, H, W]


@dataclass
class ClipState:
    frames: torch.Tensor  # [B, T, 3, H, W]
    flows: ClipFlows | None
    feats: torch.Tensor | None  # [B, T, C, H, W]
    fwd: Direction
    bwd: Direction
    payload: torch.Tensor  # [BT, C_p + 3, H, W]
    exposure: torch.Tensor | None = None  # [B, T, 2] (e, known) per input frame


def _select(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return x.index_select(0, index)


def _select_geometry(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    # Compact motion maps contain BF16-rounded values. Restore FP32 before
    # spline and visibility arithmetic in the non-fused renderer as well.
    values = _select(x, index)
    return values.float() if values.dtype == torch.bfloat16 else values


def _select_traj(traj: Trajectory, index: torch.Tensor) -> Trajectory:
    return replace(traj, **{k: _select_geometry(v, index) for k, v in traj.maps().items()})


class ObsSplat(ClipModel):
    def __init__(self, cfg: ObsSplatConfig):
        super().__init__()
        cfg.check()
        self.cfg = cfg
        self.render_chunk = cfg.render_chunk
        self.flow = RAFTFlow(cfg.raft, cfg.raft_iters)
        self.encoder = rvrt.RVRTEncoder(
            replace(ENCODERS[cfg.encoder], out_channels=cfg.feat_ch),
            EXPOSURE_COND_CHANNELS[cfg.exposure_cond],
        )
        self.motion = MotionHead(
            cfg.feat_ch, cfg.motion_width, cfg.motion_depth, cfg.num_knots, cfg.vis_knots
        )
        self.spline = ResidualBSpline(cfg.num_knots, cfg.knots)
        self.visibility = Visibility(cfg.vis_knots, mode=cfg.visibility)
        self.payload = PayloadHead(cfg.feat_ch, cfg.payload_ch, 0)
        map_ch = self.payload.channels + 1  # payload, RGB, consistency error
        rgb = slice(cfg.payload_ch, cfg.payload_ch + 3)
        self.fusion = SetFusion(map_ch, cfg.fusion_embed, rgb_slice=rgb, coverage=cfg.fusion_coverage)
        self.decoder = S2DDecoder(
            self.fusion.out_channels,
            cfg.decoder_width,
            cfg.decoder_blocks,
            exposure_dim=2 * self.cond_dims if self.uses_exposure else 0,
        )
        self.scale_head = ScaleHead(cfg.decoder_width) if cfg.scale_head == "learned" else None

    @property
    def uses_exposure(self) -> bool:
        return self.cfg.exposure_cond != "none"

    @property
    def cond_dims(self) -> int:
        """Per-frame conditioning inputs: (e, known)."""
        return 2

    def _exposure_maps(self, exposure: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """Encoder conditioning ``[B, T, 2, H, W]``: (e, known) per frame broadcast over the frame."""
        b, t, d = exposure.shape
        return exposure.float()[..., None, None].expand(b, t, d, *hw)

    # ------------------------------------------------------------------ encode
    def stream_encode(self, frames, exposure=None):
        state = super().stream_encode(frames, exposure)
        # Rendering only reads the derived trajectories, visibility and payload.
        state.flows = state.feats = None
        return state

    def _direction(self, inp, coeffs, vis, z) -> Direction:
        c = self.visibility.consistency(inp.err[:, 0], inp.var[:, 0])
        if not self.cfg.consistency_weight:
            c = torch.ones_like(c)
        traj = Trajectory(flow=inp.flow, coeffs=coeffs, flow_back=inp.flow_other)
        return Direction(traj, vis, z, c, inp.err)

    def _exposure_inputs(self, frames: torch.Tensor, exposure: torch.Tensor | None) -> torch.Tensor | None:
        """The encoder's (e, known) inputs ``[B, T, 2]`` of ``frames [B, T, ...]`` (zeros: unknown), or None."""
        if not self.uses_exposure:
            return None
        b, t = frames.shape[:2]
        d = self.cond_dims
        if exposure is None:
            exposure = frames.new_zeros(b, t, d)
        exposure = exposure[..., :d]
        if exposure.shape != (b, t, d):
            raise ValueError(f"exposure {tuple(exposure.shape)}, expected {(b, t, d)}")
        return exposure

    def encode(
        self,
        frames: torch.Tensor,
        flows: ClipFlows | None = None,
        exposure: torch.Tensor | None = None,
        shallow: torch.Tensor | None = None,
        intervals: tuple[int, int] | None = None,
    ) -> ClipState:
        """``frames [B, T, 3, H, W]`` in [0, 1]. ``exposure [B, T, 2]``: per input frame the exposure
        fraction e of the frame interval and a known flag (1; 0 with e = 0 when the exposure is
        unknown); None means unknown. ``flows`` skips the flow network; ``shallow`` (the encoder's
        per-frame shallow features, ``RVRTEncoder.shallow``) its shallow extractor.

        ``intervals`` = [i0, i1]: only targets of these intervals will be rendered from the state. Rendering
        interval i reads frame i's forward and frame i + 1's backward direction and both frames' payloads,
        whose inputs are the features of frames i and i + 1 (and the clip's flows): the per-frame parts of the
        encode (the encoder's reconstruction, the motion and payload heads) then run on frames [i0, i1 + 1]
        only, and the other frames' entries are zeros. The rendered frames are the same."""
        b, t = frames.shape[:2]
        if flows is None:
            flows = self.flow(frames)
        check_abort()
        advance("Estimating Motion")
        needed = None
        if intervals is not None:
            f0, f1 = max(0, intervals[0]), min(t, intervals[1] + 2)
            if f0 < f1 and (f0, f1) != (0, t):
                needed = (f0, f1)
        exposure = self._exposure_inputs(frames, exposure)
        if exposure is not None:
            cond = self._exposure_maps(exposure, frames.shape[-2:])
            feats = self.encoder(frames, flows, cond, shallow=shallow, needed=needed)
        else:
            feats = self.encoder(frames, flows, shallow=shallow, needed=needed)
        check_abort()
        state = self._encode_heads(frames, flows, feats, exposure, needed)
        advance("Preparing Motion Maps")
        return state

    def _encode_heads(self, frames, flows, feats, exposure, needed):
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, triton_enabled

        b, t = frames.shape[:2]
        payload = None
        if (
            needed is None
            and not torch.is_grad_enabled()
            and feats.is_cuda
            and triton_enabled()
            and feats.dtype == torch.bfloat16
            and feats.shape[2] == 64
            and t >= 2
            and min(feats.shape[-2:]) >= 2
            and flows.fwd.dtype == flows.bwd.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            from postprocessing.obssplat.core.models.motion.packed import pack_motion

            packing = (
                feats,
                flows.fwd,
                flows.bwd,
                self.visibility.log_alpha.exp(),
                self.visibility.log_beta.exp(),
                self.motion.flow_scale,
                self.cfg.consistency_weight,
                gluon_supported()
                and torch.cuda.get_device_capability(feats.device) in ((8, 0), (8, 6), (8, 9), (12, 0)),
            )
            if (
                self.cfg.motion_width == 64
                and self.cfg.motion_depth == 4
                and self.cfg.num_knots == 16
                and self.cfg.vis_knots == 4
                and self.cfg.payload_ch == 16
                and self.motion.coeff.weight.dtype == torch.float32
            ):
                from postprocessing.obssplat.core.models.motion.convolutions import head_convs

                layers = [
                    *(self.motion.trunk[i] for i in range(0, len(self.motion.trunk), 2)),
                    self.motion.coeff,
                    self.motion.vis,
                    self.payload.payload[0],
                    self.payload.payload[2],
                ]
                maps, payload, pair, err, c = head_convs(
                    *packing,
                    frames.flatten(0, 1),
                    [m.weight for m in layers],
                    [m.bias for m in layers],
                    compact=not gluon_supported(),
                )
                coeffs = maps[..., :32].unflatten(-1, (2, 16)).permute(0, 3, 1, 2, 4)
                vis, z = maps[..., 32:36], maps[..., 36]
            else:
                x, pair, err, c = pack_motion(*packing)
                coeffs, vis, z = self.motion.from_packed(x)

            def direction(d):
                sl = slice(d * b * t, (d + 1) * b * t)
                return Direction(
                    Trajectory(flow=pair[d], coeffs=coeffs[sl], flow_back=pair[1 - d]),
                    vis[sl],
                    z[sl],
                    c[d],
                    err[d, :, None],
                )

            fwd, bwd = direction(0), direction(1)
            if payload is None:
                payload, _ = self.payload(feats.flatten(0, 1), frames.flatten(0, 1))
            return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)
        inp_f = direction_inputs(feats, flows.fwd, flows.bwd)
        inp_b = backward_inputs(feats, flows.fwd, flows.bwd)
        fields = inp_f.__dataclass_fields__
        if needed is None:
            both = type(inp_f)(*(torch.cat([getattr(inp_f, k), getattr(inp_b, k)]) for k in fields))
            coeffs, vis, z = self.motion(both)
            fwd = self._direction(inp_f, *(x[: b * t] for x in (coeffs, vis, z)))
            bwd = self._direction(inp_b, *(x[b * t :] for x in (coeffs, vis, z)))
            payload, _ = self.payload(feats.flatten(0, 1), frames.flatten(0, 1))
            return ClipState(frames, flows, feats, fwd, bwd, payload, exposure)
        # the heads (per-image convolutions) on the needed frames of every clip; zeros elsewhere
        sel = torch.cat([torch.arange(c * t + needed[0], c * t + needed[1]) for c in range(b)]).to(
            frames.device
        )
        n = len(sel)
        both = type(inp_f)(
            *(
                torch.cat([getattr(inp_f, k).index_select(0, sel), getattr(inp_b, k).index_select(0, sel)])
                for k in fields
            )
        )
        out = self.motion(both)

        def spread(x: torch.Tensor) -> torch.Tensor:
            full = x.new_zeros(b * t, *x.shape[1:])
            return full.index_copy_(0, sel, x)

        fwd = self._direction(inp_f, *(spread(x[:n]) for x in out))
        bwd = self._direction(inp_b, *(spread(x[n:]) for x in out))
        payload, _ = self.payload(
            feats.flatten(0, 1).index_select(0, sel), frames.flatten(0, 1).index_select(0, sel)
        )
        return ClipState(frames, flows, feats, fwd, bwd, spread(payload), exposure)

    def encode_shared(
        self,
        frames: torch.Tensor,
        start: int,
        stop: int,
        exposure: torch.Tensor | None,
        share: WindowShare,
        intervals: tuple[int, int] | None = None,
    ) -> ClipState:
        """``encode`` of the streaming window ``[start, stop)`` of a clip ``frames [T, 3, H, W]`` (``exposure [T, 2]``
        or None), with the parts that do not depend on the window shared between the windows of one ``video`` call
        (``share``): the flows of each consecutive frame pair (RAFT runs on the pair alone) and each frame's
        shallow encoder features (a function of the frame and its exposure alone). The same values as ``encode``
        (``intervals``: the window's rendered intervals, relative to ``start``; see ``encode``)."""
        window = frames[start:stop].unsqueeze(0)
        exp = None if exposure is None else exposure[start:stop].unsqueeze(0)

        def flows_of(a: int, b: int) -> ClipFlows:  # frames [a, b)
            return self.flow(frames[a:b].unsqueeze(0))

        def shallow_of(a: int, b: int) -> torch.Tensor:  # frames [a, b)
            part = frames[a:b].unsqueeze(0)
            e = self._exposure_inputs(part, None if exposure is None else exposure[a:b].unsqueeze(0))
            cond = None if e is None else self._exposure_maps(e, part.shape[-2:])
            return self.encoder.shallow(part, cond)

        flows = share.flows(flows_of, start, stop)
        shallow = share.shallow(shallow_of, start, stop)
        return self.encode(window, flows=flows, exposure=exp, shallow=shallow, intervals=intervals)

    # ------------------------------------------------------------------ render
    def _sources(self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor):
        """Per source: (frame index into B·T, displacement [BM, 2, H, W], weight [BM, H, W], |Δt|,
        direction). Targets of all clips (``flat_targets``): BM = B·M."""
        b, t = state.frames.shape[:2]
        clip, t_m, tau_m = flat_targets(b, interval, tau, state.frames.device)
        base, spline, vis = self.cfg.base, self.spline, self.visibility

        def idx(offset):
            frame = t_m + offset
            valid = ((frame >= 0) & (frame < t)).float()
            return clip * t + frame.clamp(0, t - 1), valid

        def weight(d: Direction, index, s):
            return vis.at(_select_geometry(d.vis, index), _select_geometry(d.z, index), _select(d.c, index), s)

        def disp(d: Direction, index, s):
            return displacement_at(_select_traj(d.traj, index), s, spline, base)

        i0, v0 = idx(0)  # frame t, forward, τ
        i1, v1 = idx(1)  # frame t+1, backward, 1 − τ
        s1 = 1 - tau_m
        return [
            (
                i0,
                disp(state.fwd, i0, tau_m),
                weight(state.fwd, i0, tau_m) * v0[:, None, None],
                tau_m,
                state.fwd,
            ),
            (i1, disp(state.bwd, i1, s1), weight(state.bwd, i1, s1) * v1[:, None, None], s1, state.bwd),
        ]

    def renders_scale(self, space_scale: int) -> bool:
        return self.scale_head is not None and space_scale > 4

    def _fuse_sources(
        self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor, project: bool = False
    ):
        """Gather the payloads and FP32 splat geometry, then fuse the two splatted sources."""
        b, t, _, h, w = state.frames.shape
        clip, frame, tau_m = flat_targets(b, interval, tau, state.frames.device)
        if (
            project
            and self.cfg.base == "linear"
            and self.visibility.mode == "decoupled"
            and 0 < self.spline.num_knots <= 64
            and 0 < self.visibility.num_knots <= 64
            and 0 < state.payload.shape[1] < 64
            and frame.dtype in (torch.int32, torch.int64)
            and state.fwd.traj.flow.dtype == state.bwd.traj.flow.dtype == torch.float32
        ):
            with torch.autocast(state.frames.device.type, enabled=False):
                frames = torch.stack((frame, frame + 1), dim=1).long()
                valid = ((frames >= 0) & (frames < t)).float()
                ids = clip[:, None] * t + frames.clamp(0, t - 1)
                dt = torch.stack((tau_m, 1 - tau_m), 1)
                basis = self.spline.basis(dt.flatten()).view(*dt.shape, -1)
                vb = self.visibility.spline.rho_basis(dt.flatten()).view(*dt.shape, -1)
                maps = [
                    v
                    for d in (state.fwd, state.bwd)
                    for v in (d.traj.flow, d.traj.coeffs, d.vis, d.z, d.c, d.err)
                ]
                from postprocessing.obssplat.core.models.motion.source_maps import source_maps

                payload, pos, weights = source_maps(
                    state.payload, maps, ids, dt, valid, basis, vb, self.visibility.clamp
                )
            fused, base = self.fusion._fuse_splat(
                payload, pos, weights, dt, (h, w), projection=self.decoder.inp
            )
            return tau_m, ids.unbind(1), fused, base
        sources = self._sources(state, interval, tau)
        bm = len(sources[0][0])
        grid = pixel_grid(bm, h, w, torch.float32, state.frames.device)
        with torch.autocast(state.frames.device.type, enabled=False):
            pos, weights, payloads, dts = [], [], [], []
            for index, disp, wgt, dt, d in sources:
                lr = grid + disp.float()
                pos.append(splat.lr_to_hr(lr).flatten(2).transpose(1, 2))
                weights.append(wgt.flatten(1))
                payloads.append(torch.cat([_select(state.payload, index).float(), _select(d.err, index)], 1))
                dts.append(dt)
            payload = torch.stack(payloads, 1).flatten(0, 1).flatten(2).transpose(1, 2)  # [BM·N, HW, C_x]
            pos = torch.stack(pos, 1).flatten(0, 1)
            weights = torch.stack(weights, 1).flatten(0, 1)
        fused, base = self.fusion._fuse_splat(
            payload,
            pos,
            weights,
            torch.stack(dts, 1),
            (h, w),
            projection=self.decoder.inp if project else None,
        )
        return tau_m, (sources[0][0], sources[1][0]), fused, base

    def render(
        self, state: ClipState, interval: torch.Tensor, tau: torch.Tensor, scale: int = 4
    ) -> torch.Tensor:
        """Targets (``interval``, ``tau``: ``[M]`` shared by every clip, or ``[B, M]`` per clip) →
        ``[B·M, 3, s·H, s·W]``, clip-major. ``scale`` ≠ 4: the ×4 frame resampled to ×``scale``
        (bicubic, antialiased below 4) or, with the learned scale head and ``scale`` > 4, refined by it."""
        from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

        h, w = state.frames.shape[-2:]
        project = (
            not torch.is_grad_enabled()
            and state.frames.is_cuda
            and triton_enabled()
            and self.fusion.out_memory_format == torch.channels_last
            and self.decoder.inp.weight.shape == (192, 256, 1, 1)
            and self.decoder.inp.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        tau_m, indices, tokens, base = self._fuse_sources(state, interval, tau, project)
        check_abort()
        learned_scale = self.scale_head is not None and scale > 4
        exposure = None
        if self.uses_exposure:  # (e, known) of the target's keyframes t and t + 1
            flat = state.exposure.flatten(0, 1)
            a, b = _select(flat, indices[0]), _select(flat, indices[1])
            exposure = torch.cat([a[:, :2], b[:, :2]], 1)
        if project:
            x_list = [tokens]
            del tokens
            x = self.decoder._decode(
                x_list, tau_m, learned_scale, exposure, x_list[0].dtype, base if self.cfg.rgb_base else None
            )
        else:
            x = self.decoder(tokens, tau_m, return_features=learned_scale, exposure=exposure)
        if learned_scale:
            x, features = x
        if self.cfg.rgb_base and not project:
            x = base + x
        if scale != 4:
            size = (h * scale, w * scale)
            if learned_scale:
                with torch.autocast(state.frames.device.type, enabled=False):
                    return self.scale_head(features.float(), x, size)
            return torch.nn.functional.interpolate(x, size=size, mode="bicubic", antialias=scale < 4)
        return x
