# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Clip-level inference: streaming windows and output scheduling.

``encode`` runs once per clip (flow, encoder, per-frame heads); ``render`` produces output frames for
(interval t, τ) pairs, shared by the batch (``[M]``) or per clip (``[B, M]``); ``forward`` = encode +
render. ``video`` encodes long clips in overlapping streaming windows (``windows``): LR uint8
``[T, 3, h, w]`` → float RGB chunks ``[n, 3, s·h, s·w]``, frame n = interval n // r at τ = (n mod r) / r;
the last frame is interval T − 1 at τ = 0. The core grid is ×4; ×2 resamples the ×4 output bicubically
(antialiased), ×6 and ×8 refine the bicubic resize with the learned scale head.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from mmgp.runtime import free_vram
from postprocessing.obssplat.core import advance, check_abort, progress

CORE_SCALE = 4


def flat_targets(
    batch: int, interval: torch.Tensor, tau: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Targets shared by the batch (``[M]``) or per clip (``[B, M]``) → (clip index, interval, τ),
    each ``[B·M]`` in clip-major order (the order of ``render``'s output)."""
    interval, tau = interval.to(device), tau.to(device).float()
    if interval.shape != tau.shape or interval.ndim not in (1, 2):
        raise ValueError(
            f"interval {tuple(interval.shape)} and tau {tuple(tau.shape)}: expected [M] or [B, M]"
        )
    if interval.ndim == 2 and interval.shape[0] != batch:
        raise ValueError(f"per-clip targets for {interval.shape[0]} clips, batch has {batch}")
    m = interval.shape[-1]
    clip = torch.arange(batch, device=device).repeat_interleave(m)
    if interval.ndim == 1:
        return clip, interval.repeat(batch), tau.repeat(batch)
    return clip, interval.flatten(), tau.flatten()


def output_targets(num_in: int, time_scale: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(interval [N], tau [N])`` for the N = (T − 1)·r + 1 output frames of a clip."""
    n = torch.arange((num_in - 1) * time_scale + 1, device=device)
    return n // time_scale, (n % time_scale).float() / time_scale


def _pipeline_tail(
    count: int, chunk: int, pixels: int, scale: int, cap: int, budget: int, min_frames: int = 2
) -> int:
    """Choose a render chunk for the last untiled window with pipelined D2H.

    Only the last copy cannot overlap the next render. Aim for about two
    megapixels in that copy. A single large output suffices on Ada.
    """
    output = pixels * scale**2
    tail = max(min_frames, (2 << 20) // output)
    if count <= chunk:
        # Add a launch only if there's a substantial transfer to hide.
        if count <= 2 * tail or count * output < 6 << 20:
            return chunk
        return count - tail
    # Spread the remaining frames over the existing preceding batches.
    # Banded splatting and the register-resident scale MLP let these batches
    # use a smaller allowance per pixel than the generic renderer.
    preceding = (count - 1) // chunk
    limit = budget // (384 * pixels * max(CORE_SCALE, scale) ** 2)
    return max(chunk, min(cap, limit, (count - tail) // preceding))


class WindowShare:
    """The window-independent encodings of one ``video`` call, shared by its overlapping streaming windows and
    dropped with the call (nothing persists across calls): per consecutive frame pair its flows, per frame its
    shallow encoder features. Each is computed once, for runs of the frames that no earlier window covered,
    with the same per-pair / per-frame function the window would apply, so the values are the same."""

    def __init__(self) -> None:
        self._fwd: dict[int, torch.Tensor] = {}  # pair i (frames i, i + 1): [B, 2, H, W]
        self._bwd: dict[int, torch.Tensor] = {}
        self._shallow: dict[int, torch.Tensor] = {}  # frame i: [B, H, W, C]

    @staticmethod
    def _runs(missing: list[int]) -> list[tuple[int, int]]:
        """Maximal runs [a, b) of consecutive indices."""
        runs: list[tuple[int, int]] = []
        for i in missing:
            if runs and runs[-1][1] == i:
                runs[-1] = (runs[-1][0], i + 1)
            else:
                runs.append((i, i + 1))
        return runs

    def flows(self, flows_of, start: int, stop: int):
        """``ClipFlows`` of frames [start, stop); ``flows_of(a, b)``: the flows of frames [a, b)."""
        for i in [i for i in self._fwd if i < start]:  # windows advance: earlier pairs are not read again
            del self._fwd[i], self._bwd[i]
        for a, b in self._runs([i for i in range(start, stop - 1) if i not in self._fwd]):
            f = flows_of(a, b + 1)  # pairs a .. b - 1
            for i in range(a, b):
                self._fwd[i], self._bwd[i] = f.fwd[:, i - a], f.bwd[:, i - a]
        pairs = range(start, stop - 1)
        from postprocessing.obssplat.core.models.flow.raft import ClipFlows

        return ClipFlows(
            fwd=torch.stack([self._fwd[i] for i in pairs], 1),
            bwd=torch.stack([self._bwd[i] for i in pairs], 1),
        )

    def shallow(self, shallow_of, start: int, stop: int) -> torch.Tensor:
        """Shallow features ``[B, T, H, W, C]`` of frames [start, stop); ``shallow_of(a, b)``: those of [a, b)."""
        for i in [i for i in self._shallow if i < start]:
            del self._shallow[i]
        for a, b in self._runs([i for i in range(start, stop) if i not in self._shallow]):
            s = shallow_of(a, b)
            for i in range(a, b):
                self._shallow[i] = s[:, i - a]
        return torch.stack([self._shallow[i] for i in range(start, stop)], 1)


class ClipModel(nn.Module):
    render_chunk: int = 8
    render_byte_budget: int | None = None  # approximate eager render working set
    core_cache_tokens: int = 0  # optional L2 target for core-only batches
    scale_head_bytes_per_pixel: int = 1024  # includes high-resolution MLP activations by default
    autocast_dtype: torch.dtype | None = torch.bfloat16
    # Streaming inference: encode windows of this many input frames instead of the whole clip.
    # Encoder activations grow linearly with the window (~0.6 GiB/frame at 320×180 LR). 20 frames with
    # a (2, 2) halo: the recurrent encoder, trained on 14-frame clips, still uses the longer context.
    encode_window: int | None = 20
    encode_halo: tuple[int, int] | None = None  # None: default_halo, widened to source_halo()
    default_halo: tuple[int, int] = (2, 2)
    pad_render_chunks: bool = True  # static render shapes (see _pad_size)
    # Share independent encodings between overlapping windows in one video call.
    share_windows: bool = True
    uses_exposure: bool = False  # encode takes per-frame exposure inputs

    def encode(self, frames: torch.Tensor, flows=None):
        """``frames [B, T, 3, H, W]`` in [0, 1] → per-clip state. ``flows`` (``ClipFlows``) skips
        the flow network."""
        raise NotImplementedError

    def render(self, state, interval: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Targets (``interval``, ``tau``: ``[M]`` shared by every clip, or ``[B, M]`` per clip) →
        ``[B·M, 3, 4H, 4W]``, clip-major."""
        raise NotImplementedError

    def renders_scale(self, space_scale: int) -> bool:
        """True if ``render(..., scale=space_scale)`` produces that scale itself (the learned scale
        head); otherwise ``video`` resamples the ×4 output bicubically."""
        return False

    def forward(
        self, frames: torch.Tensor, interval: torch.Tensor, tau: torch.Tensor, flows=None
    ) -> torch.Tensor:
        return self.render(self.encode(frames, flows), interval, tau)

    def stream_encode(self, frames: torch.Tensor, exposure: torch.Tensor | None = None):
        if self.uses_exposure:
            return self.encode(frames, exposure=exposure)
        return self.encode(frames)

    def train(self, mode: bool = True):
        """The flow network always stays in eval mode: RAFT's context encoder has BatchNorm, whose
        statistics stay frozen."""
        super().train(mode)
        flow = getattr(self, "flow", None)
        if flow is not None:
            flow.eval()
        return self

    def set_flow_trainable(self, trainable: bool) -> None:
        for p in self.flow.parameters():
            p.requires_grad_(trainable)

    def autocast(self, device: torch.device):
        enabled = self.autocast_dtype is not None and device.type == "cuda"
        return torch.autocast(device.type, dtype=self.autocast_dtype or torch.bfloat16, enabled=enabled)

    def source_halo(self) -> tuple[int, int]:
        """The least (before, after) halo: rendering interval t reads frames t and t + 1; one frame
        before keeps the recurrent encoder's context on both sides, as in training. Models whose
        sources reach further (ObsSplat's chained sources read t − 1 and t + 2) override this."""
        return (1, 1)

    def halo(self) -> tuple[int, int]:
        """(before, after) input frames a streaming window keeps around the frames it owns:
        ``encode_halo`` if set, else ``default_halo`` widened to ``source_halo()``."""
        if self.encode_halo is not None:
            return self.encode_halo
        (s0, s1), (d0, d1) = self.source_halo(), self.default_halo
        return (max(s0, d0), max(s1, d1))

    def owned_frames(self) -> int | None:
        """Input frames owned by a full streaming window (None without windows)."""
        if self.encode_window is None:
            return None
        owned = self.encode_window - sum(self.halo())
        if owned < 1:
            raise ValueError(
                f"encode_window {self.encode_window} leaves no frames besides the halo {self.halo()}"
            )
        return owned

    def windows(self, num_in: int) -> list[tuple[int, int, int, int]]:
        """Streaming windows ``(start, stop, owned_start, owned_stop)`` in input-frame units.

        ``encode_window`` frames are encoded, and the owned frames are rendered from that state.
        Every frame an owned interval reads (``halo()`` around it) lies inside the window, unless it
        is beyond the clip. Returns one window for clips not longer than ``encode_window``.
        """
        win, owned = self.encode_window, self.owned_frames()
        if win is None or num_in <= win:
            return [(0, num_in, 0, num_in)]
        left, right = self.halo()
        out, s = [], 0
        while s < num_in:
            e = min(s + owned, num_in)
            w0 = max(0, min(s - left, num_in - win))
            w1 = min(num_in, max(e + right, w0 + win))
            out.append((w0, w1, s, e))
            s = e
        return out

    @torch.no_grad()
    def video(
        self,
        lr: torch.Tensor,
        space_scale: int,
        time_scale: int,
        exposure: torch.Tensor | None = None,
        targets: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Iterator[torch.Tensor]:
        """``exposure [T, 2]`` (e, known) per input frame, for models that use it (None: unknown).
        ``targets`` = (interval [N] in input indices, ascending, ≤ T − 2; τ [N] in [0, 1]) replaces the
        regular output grid of ``time_scale``."""
        frames = lr.float().div_(255.0) if lr.dtype == torch.uint8 else lr  # [T, 3, h, w]
        if exposure is not None and len(exposure) != len(frames):
            raise ValueError(f"exposure for {len(exposure)} frames, the clip has {len(frames)}")
        if exposure is not None:
            exposure = exposure.to(frames.device, torch.float32)
        h, w = frames.shape[-2:]
        num_in = frames.shape[0]
        total = (num_in - 1) * time_scale + 1
        if targets is not None:
            t_int = targets[0].to(frames.device).long()
            t_tau = targets[1].to(frames.device).float()
            if t_int.numel() and (
                int(t_int.min()) < 0 or int(t_int.max()) > num_in - 2 or bool((t_int.diff() < 0).any())
            ):
                raise ValueError("target intervals must be ascending and within [0, T − 2]")
        windows = self.windows(num_in)
        # CPU inference: the window-independent encodings computed once for overlapping windows (exact)
        share = None
        if (
            self.share_windows
            and len(windows) > 1
            and hasattr(self, "encode_shared")
            and frames.device.type == "cpu"
        ):
            share = WindowShare()
        with self.autocast(frames.device):
            for w0, w1, own0, own1 in windows:
                if targets is None:
                    n = torch.arange(own0 * time_scale, min(own1 * time_scale, total), device=frames.device)
                    interval = n // time_scale - w0
                    tau = (n % time_scale).float() / time_scale
                else:
                    sel = (t_int >= own0) & (t_int < own1)
                    interval, tau = t_int[sel] - w0, t_tau[sel]
                if (tracker := progress.get()) is not None:
                    tracker.begin(w1 - w0, len(tau))
                # slice, then add the batch dim: its stride then follows the window length. A slice of
                # [1, T, ...] keeps the clip-length stride (still "contiguous" for a size-1 dim), and
                # torch.compile guards on strides: one recompilation per clip length otherwise.
                if share is not None:
                    # the window renders these intervals only: its per-frame encode tails run on the frames
                    # they read (the same rendered values)
                    rendered = (int(interval.min()), int(interval.max())) if len(interval) else None
                    state = self.encode_shared(frames, w0, w1, exposure, share, intervals=rendered)
                else:
                    window = None if exposure is None else exposure[w0:w1].unsqueeze(0)
                    state = self.stream_encode(frames[w0:w1].unsqueeze(0), window)
                chunk = self.render_batch_size(h, w, space_scale, len(tau))
                if (
                    own1 == num_in
                    and not self.pad_render_chunks
                    and self.render_byte_budget is not None
                    and frames.is_cuda
                    and (capability := torch.cuda.get_device_capability(frames.device))
                    in ((8, 0), (8, 6), (8, 9), (12, 0))
                ):
                    chunk = _pipeline_tail(
                        len(tau),
                        chunk,
                        h * w,
                        space_scale,
                        self.render_chunk,
                        self.render_byte_budget,
                        min_frames=1 if capability in ((8, 0), (8, 6), (8, 9)) else 2,
                    )
                for start in range(0, len(tau), chunk):
                    stop = start + chunk
                    if self.renders_scale(space_scale):
                        out = self._render_padded(
                            state, interval[start:stop], tau[start:stop], time_scale, scale=space_scale
                        )
                        yield out
                        del out
                        continue
                    out = self._render_padded(state, interval[start:stop], tau[start:stop], time_scale)
                    if space_scale != CORE_SCALE:
                        out = F.interpolate(
                            out,
                            size=(h * space_scale, w * space_scale),
                            mode="bicubic",
                            antialias=space_scale < CORE_SCALE,
                        )
                    yield out
                    del out
                del state

    def render_batch_size(self, height: int, width: int, scale: int, count: int) -> int:
        """Eager batches amortize launches on small frames but bound the live HR activations.

        Use the actual tile including its halo. Downscaled frames still render on the core grid.
        Static padded rendering uses the configured fixed chunk instead.
        """
        if self.pad_render_chunks or self.render_byte_budget is None:
            return self.render_chunk
        from postprocessing.obssplat.core.models.splat import ops as splat_ops
        from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

        dev = next(self.parameters(), None)
        is_cuda = dev is not None and dev.device.type == "cuda"
        # Budget for both the core renderer (~0.5 KiB per core-grid pixel with fused Triton;
        # ~4 KiB per core-grid pixel when falling back to PyTorch reference splat + SetFusion)
        # and the output-grid working set of the selected scale head.
        ref_splat = is_cuda and (splat_ops.get_impl() == "reference" or not triton_enabled())
        core_bytes = 4096 if ref_splat else 512
        per_token = CORE_SCALE**2 * core_bytes
        if self.renders_scale(scale):
            scale_bytes = 2048 if (is_cuda and not triton_enabled()) else self.scale_head_bytes_per_pixel
            per_token = max(per_token, scale**2 * scale_bytes)
        budget = self.render_byte_budget
        if is_cuda and dev is not None:
            budget = min(budget, max(128 << 20, free_vram() // 2))
        pixels = height * width
        limit = min(self.render_chunk, max(1, budget // (pixels * per_token)))
        # Only shrink batches when the decoder can keep a whole frame in L2.
        # Otherwise amortize launches as for the learned scale head.
        if scale <= CORE_SCALE and not ref_splat and pixels <= self.core_cache_tokens:
            limit = min(limit, self.core_cache_tokens // pixels)
        # Balance the tail without adding any batches or materializing duplicate targets.
        batches = max(1, (count + limit - 1) // limit)
        return max(1, (count + batches - 1) // batches)

    def _pad_size(self, valid: int, time_scale: int) -> int:
        """Targets rendered for a chunk of ``valid`` frames.

        Shapes must not depend on the clip length: torch.compile recompiles for every new chunk
        size (and CUDA graphs / TensorRT need static shapes). A full window owns ``owned · r``
        output frames, so its chunks are ``render_chunk`` and a fixed remainder ``rem``. Shorter
        chunks (the clip's end) are padded to ``rem`` if they fit, else to ``render_chunk``. The
        only waste is the clip's last chunk."""
        if not self.pad_render_chunks or valid == self.render_chunk:
            return valid
        owned = self.owned_frames()
        rem = owned * time_scale % self.render_chunk if owned is not None else 0
        return rem if 0 < valid <= rem else self.render_chunk

    def _render_padded(
        self, state, interval: torch.Tensor, tau: torch.Tensor, time_scale: int, **render_kw
    ) -> torch.Tensor:
        """Renders a chunk padded with copies of its last target (see ``_pad_size``). Targets are
        rendered independently, so the padding does not change the kept frames."""
        check_abort()
        valid = len(tau)
        extra = self._pad_size(valid, time_scale) - valid
        if extra:
            interval = torch.cat([interval, interval[-1:].expand(extra)])
            tau = torch.cat([tau, tau[-1:].expand(extra)])
        out = self.render(state, interval, tau, **render_kw)[:valid].float()  # one clip (B = 1)
        advance("Rendering Frames", valid)
        return out
