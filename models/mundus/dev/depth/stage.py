# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The stage that predicts depth and normals on a set of views."""

from mmgp import runtime

import torch
from torch import Tensor
from tqdm import tqdm
from shared.utils.phase_progress import check_abort, PhaseProgress, set_phase_status

from models.mundus.dev.align.anchor import anchor_views
from models.mundus.moge3 import MoGe3


class DepthStage:
    """Predicts the depth of views and anchors it to what is known.

    The normals of the last run stay in `last_normals` until they are read.
    """

    def __init__(self, model: MoGe3) -> None:
        self.moge = model
        self.last_normals: Tensor | None = None

    @property
    def device(self) -> torch.device:
        """The device the depth model is on."""
        return runtime.execution_device(self.moge)

    def run(
        self,
        rgb: Tensor,
        depth: Tensor,
        mask: Tensor,
        fovs: list[float],
    ) -> Tensor:
        """Return the depth of each view, in the scale of the known depth."""
        raws, normals = [], []
        device = self.device
        title = "Estimating Hidden Surface Depth"
        with PhaseProgress(len(rgb), title, "views") as progress:
            for index in tqdm(range(len(rgb)), desc=title, unit="view"):
                check_abort()
                image = rgb[index].to(device, torch.float32)
                raws.append(self.moge(image[None], tokens=2500, fov=float(fovs[index])))
                check_abort()
                normals.append(self.moge(image[None], tokens=600, normals_only=True))
                progress.advance()
        set_phase_status("Aligning Hidden Surfaces")
        predictions = anchor_views(torch.stack(raws), depth, mask, device)
        self.last_normals = torch.stack(normals)
        return predictions
