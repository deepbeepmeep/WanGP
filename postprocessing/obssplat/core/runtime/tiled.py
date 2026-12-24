# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Spatially tiled ``ClipModel.video`` for inputs larger than one GPU pass.

One encode of a 20-input window fits this GPU up to LR ~800×450; security-camera inputs are
720p–4MP. ``tiled_video`` splits every streaming window (``ClipModel.windows``) into overlapping LR
tiles: each tile is encoded with ``halo`` extra LR pixels of context on every side, its targets are
rendered, the tile's own box is cut out of the output, and neighbouring boxes are blended with linear
ramps over ``overlap`` LR pixels (weights sum to one everywhere). Frames that fit one tile take
``ClipModel.video`` unchanged. The yielded chunks follow ``video``'s protocol: float RGB
``[n, 3, s·h, s·w]`` in output-frame order; a window's outputs are accumulated in groups of at most
``max_group_bytes`` (re-encoding the tiles per group only when a window's outputs exceed it).
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F

from mmgp.runtime import free_vram
from postprocessing.obssplat.core import check_abort, progress
from postprocessing.obssplat.core.models.clip_model import CORE_SCALE, ClipModel

DEFAULT_TILE = 448
AUTO_TILE_CANDIDATES = (448, 384, 320, 256, 192, 128)


def auto_tile_size(
    h: int,
    w: int,
    scale: int,
    device: torch.device | str,
    *,
    overlap: int = 32,
    halo: int = 16,
    encode_window: int | None = 20,
    triton_active: bool | None = None,
    gluon_active: bool | None = None,
    free_bytes: int | None = None,
) -> int:
    """Choose the largest LR tile size that fits comfortably in available GPU VRAM.

    Calibrated against measured 20-frame peak reserved VRAM across all three CUDA backends
    (``triton+gluon``, portable ``triton``, and pure ``pytorch``). Returns ``448`` on CPU or
    high-VRAM GPUs and steps down smoothly (``384 -> 320 -> 256 -> 192 -> 128``) on 6-24 GiB
    cards or shared ComfyUI sessions so frames do not OOM.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return DEFAULT_TILE
    if free_bytes is None:
        free_bytes = free_vram()
    if triton_active is None:
        from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

        triton_active = triton_enabled()
    if gluon_active is None:
        if triton_active:
            from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

            gluon_active = gluon_supported()
        else:
            gluon_active = False

    # Keep ~28% of live free VRAM for render batches, stitch canvas, and OS/WDDM overhead.
    usable = max(512 << 20, int(free_bytes * 0.72))
    win = max(2, int(encode_window or 20))
    # Empirically measured peak reserved bytes per (frame * LR pixel) over a 20-frame encode:
    #   portable Triton (no Gluon): ~3550 B/fpx
    #   Triton + Gluon (3.8+ Linux): ~4450 B/fpx
    #   Pure PyTorch CUDA fallback:  ~4950 B/fpx
    if not triton_active:
        enc_bytes_per_fpx = 5000
    elif gluon_active:
        enc_bytes_per_fpx = 4450
    else:
        enc_bytes_per_fpx = 3600
    render_headroom_per_px = max(CORE_SCALE**2, scale**2) * 64
    base_reserve = 512 << 20

    for candidate in AUTO_TILE_CANDIDATES:
        eh = min(h, candidate + 2 * halo)
        ew = min(w, candidate + 2 * halo)
        patch_px = eh * ew
        est = base_reserve + win * patch_px * enc_bytes_per_fpx + patch_px * render_headroom_per_px
        if est <= usable:
            return candidate
    return AUTO_TILE_CANDIDATES[-1]


def resolve_tile_plan(
    tile: int | str | None,
    h: int,
    w: int,
    scale: int,
    device: torch.device | str,
    *,
    overlap: int = 32,
    halo: int = 16,
    encode_window: int | None = 20,
) -> tuple[int, int]:
    """Resolve ``tile`` (``'auto'``, ``0``, ``None``, or manual int) and clamp ``overlap`` safely."""
    is_auto = tile is None or tile == 0 or (isinstance(tile, str) and tile.strip().lower() == "auto")
    if is_auto:
        resolved = auto_tile_size(
            h, w, scale, device, overlap=overlap, halo=halo, encode_window=encode_window
        )
        # Ensure overlap stays strictly smaller than the chosen auto-tile (<= 25% of tile).
        max_ov = max(8, (resolved // 4) // 8 * 8)
        eff_overlap = min(overlap, max_ov) if overlap > 0 else 0
        return resolved, eff_overlap
    if isinstance(tile, str):
        try:
            val = int(tile.strip())
        except ValueError as exc:
            raise ValueError(f"tile must be 'auto' or a positive integer, got {tile!r}") from exc
    else:
        val = int(tile)
    if val < 1:
        raise ValueError(f"tile must be 'auto' (or 0) or a positive integer, got {tile!r}")
    return val, overlap


def _tile_group_plan(
    h: int,
    w: int,
    scale: int,
    device: torch.device,
    max_group_bytes: int,
) -> tuple[int, torch.device]:
    """Choose per-group output frame count and stitching device (GPU, or CPU RAM for 4K/8K)."""
    frame_bytes = max(1, 3 * h * scale * w * scale * 4)
    if device.type != "cuda":
        return max(1, int(max_group_bytes // frame_bytes)), device
    eff_budget = min(max_group_bytes, max(128 << 20, free_vram() // 8))
    # Very large frames (e.g. 8K FP32 ~380 MiB/frame) or low-VRAM sessions stitch in CPU RAM.
    if frame_bytes >= (256 << 20) or frame_bytes * 2 > eff_budget:
        cpu_budget = min(max_group_bytes, 2 << 30)
        return max(1, int(cpu_budget // frame_bytes)), torch.device("cpu")
    return max(1, int(eff_budget // frame_bytes)), device


def starts(length: int, tile: int, overlap: int) -> list[int]:
    """Tile origins covering [0, length): stride tile − overlap, the last flush with the end."""
    if not 0 <= overlap < tile:
        raise ValueError(f"need 0 <= overlap < tile, got {overlap}, {tile}")
    if length <= tile:
        return [0]
    out = list(range(0, length - tile + 1, tile - overlap))
    if out[-1] != length - tile:
        out.append(length - tile)
    return out


def tile_boxes(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """LR boxes (y0, x0, y1, x1) of the tiles of an h × w frame."""
    return [
        (y, x, min(y + tile, h), min(x + tile, w))
        for y in starts(h, tile, overlap)
        for x in starts(w, tile, overlap)
    ]


def blend_weights(
    box: tuple[int, int, int, int], h: int, w: int, scale: int, overlap: int, device=None
) -> torch.Tensor:
    """``[s·(y1 − y0), s·(x1 − x0)]`` weights of a box's output: linear ramps over the overlap with
    the neighbouring boxes (none at the frame border); the sum over all boxes is positive everywhere."""
    axes = []
    for lo, hi, length in ((box[0], box[2], h), (box[1], box[3], w)):
        axis = torch.ones((hi - lo) * scale, device=device)
        n = min(overlap * scale, len(axis) // 2)
        if n:
            ramp = torch.arange(1, n + 1, device=device, dtype=torch.float32) / (n + 1)
            if lo > 0:
                axis[:n] = ramp
            if hi < length:
                axis[-n:] = ramp.flip(0)
        axes.append(axis)
    return axes[0][:, None] * axes[1][None, :]


class _ByteCanvas:
    """Keep only unfinished overlaps in FP32, rounding once after their last contribution."""

    def __init__(self, contexts, scale, count, norm):
        boxes = [box for members in contexts.values() for box, _ in members]
        # Partition at every tile edge. Even the last, flush tile can overlap
        # several neighbours, and boxes with a shared context run together.
        ys = sorted({y for y0, _, y1, _ in boxes for y in (y0, y1)})
        xs = sorted({x for _, x0, _, x1 in boxes for x in (x0, x1)})
        self.regions, self.first, self.last = {}, {}, {}
        self.norm, self.count = norm, count
        self.pending, self.finished = {}, []
        for box in boxes:
            top, left, bottom, right = box
            regions = self.regions[box] = []
            for y, yy in zip(ys, ys[1:]):
                if y < top or yy > bottom:
                    continue
                for x, xx in zip(xs, xs[1:]):
                    if x < left or xx > right:
                        continue
                    key = (y, x)
                    self.first.setdefault(key, box)
                    self.last[key] = box
                    dst = slice(y * scale, yy * scale), slice(x * scale, xx * scale)
                    src = slice((y - top) * scale, (yy - top) * scale), slice((x - left) * scale, (xx - left) * scale)
                    regions.append((key, dst, src))

    def add(self, box, start, crop, weight):
        stop = start + len(crop)
        for key, dst, src in self.regions[box]:
            value = crop[..., src[0], src[1]] * weight[src]
            last = self.last[key] == box
            if self.first[key] == box and not last:
                # The weighted crop already owns a dense allocation.
                self.pending.setdefault(key, []).append((start, value))
                continue
            if key in self.pending:
                # Edge tiles may render a different number of frames per
                # batch. Keep the sum in the first tile's batch until the
                # last contribution, then let that allocation go.
                batches = self.pending[key]
                for i, (offset, prior) in enumerate(batches):
                    if prior is None or offset >= stop or offset + len(prior) <= start:
                        continue
                    lo, hi = max(start, offset), min(stop, offset + len(prior))
                    incoming = value[lo - start:hi - start]
                    partial = prior[lo - offset:hi - offset]
                    if last:
                        incoming.add_(partial)
                        if hi == offset + len(prior):
                            batches[i] = (offset, None)
                    else:
                        partial.add_(incoming)
                    del incoming, partial
                if last and stop == self.count:
                    del self.pending[key]
            if last:
                value.div_(self.norm[dst]).clamp_(0, 1).mul_(255).add_(.5)
                self.finished.append((start, dst, value.byte()))

    def finish(self):
        # Allocate the contiguous output after the final render state and
        # the FP32 overlaps have gone, instead of before the first encode.
        out = self.norm.new_empty((self.count, 3, *self.norm.shape), dtype=torch.uint8)
        for start, (ys, xs), data in self.finished:
            out[start:start + len(data), :, ys, xs].copy_(data)
        self.finished.clear()
        return out


@torch.no_grad()
def tiled_video(
    model: ClipModel,
    lr: torch.Tensor,
    space_scale: int,
    time_scale: int,
    exposure: torch.Tensor | None = None,
    targets: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    tile: int | str = "auto",
    overlap: int = 32,
    halo: int = 16,
    max_group_bytes: int = 8 << 30,
    pack_tiles: bool = False,
) -> Iterator[torch.Tensor]:
    """``ClipModel.video`` with spatial tiling. With pack_tiles, CUDA stitching returns RGB bytes."""
    num_in, _, h, w = lr.shape
    s, dev = space_scale, lr.device
    tile_sz, eff_overlap = resolve_tile_plan(
        tile,
        h,
        w,
        s,
        dev,
        overlap=overlap,
        halo=halo,
        encode_window=getattr(model, "encode_window", 20),
    )
    if max(h, w) <= tile_sz:
        yield from model.video(lr, space_scale, time_scale, exposure, targets)
        return
    frames = lr.float().div_(255.0) if lr.dtype == torch.uint8 else lr
    if halo < 0:
        raise ValueError(f"halo must be non-negative, got {halo}")
    if exposure is not None:
        if len(exposure) != num_in:
            raise ValueError(f"exposure for {len(exposure)} frames, the clip has {num_in}")
        exposure = exposure.to(frames.device, torch.float32)
    total = (num_in - 1) * time_scale + 1
    group, stitch_dev = _tile_group_plan(h, w, s, dev, max_group_bytes)
    boxes = tile_boxes(h, w, tile_sz, eff_overlap)
    # Bounding the unfinished area by all duplicate pixels avoids a second
    # canvas when almost the whole frame is shared by the flush edge tiles.
    duplicate = sum((y1 - y0) * (x1 - x0) for y0, x0, y1, x1 in boxes) - h * w
    pack_tiles = pack_tiles and stitch_dev.type == "cuda" and 4 * duplicate < 3 * h * w
    weights = [blend_weights(b, h, w, s, eff_overlap, stitch_dev) for b in boxes]
    norm = torch.zeros(h * s, w * s, device=stitch_dev)
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        norm[y0 * s : y1 * s, x0 * s : x1 * s] += wt
    if not bool((norm > 0).all()):
        raise RuntimeError("tile plan leaves output pixels uncovered")
    if targets is not None:
        t_int = targets[0].to(dev).long()
        t_tau = targets[1].to(dev).float()
        if t_int.numel() and (
            int(t_int.min()) < 0 or int(t_int.max()) > num_in - 2 or bool((t_int.diff() < 0).any())
        ):
            raise ValueError("target intervals must be ascending and within [0, T − 2]")
    # boxes by their encoded context (box + halo, clipped to the frame): boxes whose contexts coincide
    # (a frame barely wider than one tile) read the same patch, so its encode and renders are shared
    contexts: dict[tuple[int, int, int, int], list] = {}
    for (y0, x0, y1, x1), wt in zip(boxes, weights, strict=True):
        ctx = (max(0, y0 - halo), max(0, x0 - halo), min(h, y1 + halo), min(w, x1 + halo))
        contexts.setdefault(ctx, []).append(((y0, x0, y1, x1), wt))
    with model.autocast(dev):
        for w0, w1, own0, own1 in model.windows(num_in):
            if targets is None:
                n = torch.arange(own0 * time_scale, min(own1 * time_scale, total), device=dev)
                interval, tau = n // time_scale - w0, (n % time_scale).float() / time_scale
            else:
                sel = (t_int >= own0) & (t_int < own1)
                interval, tau = t_int[sel] - w0, t_tau[sel]
            tracker = progress.get()
            if tracker is not None:
                tracker.begin(w1 - w0, len(tau), len(contexts), group)
            for g0 in range(0, len(tau), group):
                iv, ta = interval[g0 : g0 + group], tau[g0 : g0 + group]
                canvas = _ByteCanvas(contexts, s, len(ta), norm) if pack_tiles else None
                if canvas is None:
                    out = torch.zeros(len(ta), 3, h * s, w * s, device=stitch_dev)
                for tile_no, ((cy0, cx0, cy1, cx1), members) in enumerate(contexts.items(), 1):
                    check_abort()
                    if tracker is not None:
                        tracker.tile = tile_no
                    patch = frames[w0:w1, :, cy0:cy1, cx0:cx1].unsqueeze(0)
                    window = None if exposure is None else exposure[w0:w1].unsqueeze(0)
                    if hasattr(model, "stream_encode"):
                        state = model.stream_encode(patch, window)
                    elif model.uses_exposure:
                        state = model.encode(patch, exposure=window)
                    else:
                        state = model.encode(patch)
                    chunk = (
                        model.render_batch_size(cy1 - cy0, cx1 - cx0, s, len(ta))
                        if hasattr(model, "render_batch_size")
                        else model.render_chunk
                    )
                    for c0 in range(0, len(ta), chunk):
                        c1 = c0 + chunk
                        if model.renders_scale(s):
                            o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale, scale=s)
                        else:
                            o = model._render_padded(state, iv[c0:c1], ta[c0:c1], time_scale)
                            if s != CORE_SCALE:
                                o = F.interpolate(
                                    o,
                                    size=((cy1 - cy0) * s, (cx1 - cx0) * s),
                                    mode="bicubic",
                                    antialias=s < CORE_SCALE,
                                )
                        for (y0, x0, y1, x1), wt in members:
                            oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                            crop = o[:, :, oy : oy + (y1 - y0) * s, ox : ox + (x1 - x0) * s].float()
                            if stitch_dev != crop.device:
                                crop = crop.to(stitch_dev)
                            if canvas is None:
                                out[c0:c1, :, y0 * s : y1 * s, x0 * s : x1 * s] += crop * wt
                            else:
                                canvas.add((y0, x0, y1, x1), c0, crop, wt)
                        del crop, o
                    del state
                if canvas is None:
                    yield out.div_(norm)
                    del out
                else:
                    yield canvas.finish()
                    del canvas
