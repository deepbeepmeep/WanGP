# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Filling the holes of a panorama with FLUX.1 Fill and the OneReward transformer."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
import torch
from torch import Tensor
from shared.utils.phase_progress import set_phase_status

from ..mask.fill import close_islands, working_width
from ..mask.stitch import known_canvas, stitch_fill_mask
from ..render.frame import WalkFrame
from ..render.types import RenderBundle, RenderedPanorama
from . import constants
from .erp import roll_for_fill
from .highres.erp_resampler import downsample_erp, upsample_erp_bicubic

class FluxFillInpainter:
    def __init__(self, owner, tile, callback):
        self.owner, self.tile, self.callback = owner, tile, callback

    def inpaint_panorama(
        self,
        bundles: list[RenderBundle],
        known: RenderedPanorama,
        render_res: int,
        refine_working: Callable[[Tensor, int], Tensor],
        frame: WalkFrame,
        prompt: tuple[Tensor, Tensor],
    ) -> tuple[Tensor, list[np.ndarray], list[np.ndarray], int]:
        """Fill the holes seen from a new position.

        The canvas is at most 2048 pixels wide; `refine_working` refines it there, and it is interpolated to the width
        of the panorama at the end.

        Returns:
            The painted panorama, the holes and the closed islands of each cube face, and how far it was turned.
        """
        hole, masks, islands = stitch_fill_mask(bundles, render_res, device=prompt[0].device)
        erp = known_canvas(known, hole)
        native_height, native_width = hole.shape
        shift = frame.roll_px(native_width)
        if shift:
            erp = torch.roll(erp, -shift, dims=1)
            hole = torch.roll(hole, -shift, dims=1)

        width = working_width(native_width)
        _, _, native_roll = roll_for_fill(erp, hole)
        working_roll = round(native_roll * width / native_width) % width
        native_roll = round(working_roll * native_width / width) % native_width
        if native_roll:
            erp = torch.roll(erp, -native_roll, dims=1)
            hole = torch.roll(hole, -native_roll, dims=1)
        rgb, working_hole = working_canvas(erp.cpu().numpy(), hole.cpu().numpy(), width)
        known_rgb = torch.from_numpy(rgb).to(erp.device).permute(2, 0, 1)
        image = (known_rgb * 255).round_().div_(255.)
        mask = torch.from_numpy(working_hole).to(erp.device)

        def status(title, live_only=False):
            if not live_only:
                set_phase_status(title)

        output = self.owner.fill.paint(self.owner, image, mask, prompt, constants.FILL_NUM_STEPS,
                                       constants.FLUX_SEED, self.tile, self.callback, status)
        filled = torch.where(mask.unsqueeze(0), output, known_rgb)
        del output, known_rgb, mask, image, erp, hole
        refined = refine_working(filled, working_roll + frame.roll_px(width))
        painted = upsample_erp_bicubic(refined, (native_height, native_width), transfer="linear_srgb")
        return painted, masks, islands, native_roll + shift

def working_canvas(erp: np.ndarray, hole: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a panorama and its hole to the working width; a pixel mostly hole counts as hole."""
    rgb, coverage = downsample_erp(
        erp,
        (width // 2, width),
        transfer="linear_srgb",
        coverage=(~hole).astype(np.float32),
    )
    working_hole = close_islands(coverage < 0.5)
    rgb[working_hole] = 0.0
    return rgb, working_hole
