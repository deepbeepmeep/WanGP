# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Finding the sky of a panorama with the depth model."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from mmgp import runtime
from models.mundus.surface import filter_components, nadir_weight, rotate_panorama, unrotate_map
from torch import Tensor

from models.mundus.moge3 import MoGe3
from models.mundus.dev.depth.types import DepthInputError

SKY_MASK_THRESHOLD = 0.2
SKY_PASS_WIDTH = 1024


@dataclass(frozen=True, slots=True)
class SkyPrediction:
    """How sure the model is that there is a surface, and where it sees sky."""

    validity: Tensor
    mask: Tensor


class MogeSkyModel:
    """Finds the sky from the surface probability of the depth model, read upright and rotated to cover the poles."""

    def __init__(self, model: MoGe3) -> None:
        self.model = model

    @property
    def device(self) -> torch.device:
        """The device the model is on."""
        return runtime.execution_device(self.model)

    def surface_probability(self, chw: Tensor) -> Tensor:
        """Return the probability that each pixel of a panorama shows a surface."""
        height, width = chw.shape[-2:]
        small = F.interpolate(chw[None].float(), size=(SKY_PASS_WIDTH // 2, SKY_PASS_WIDTH), mode="area")
        with torch.inference_mode():
            probability = self.model(small.to(self.device), mask_only=True)[None]
        return F.interpolate(probability[:, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]

    def predict(self, erp: Tensor, threshold: float = SKY_MASK_THRESHOLD, permissive: bool = False) -> SkyPrediction:
        """Find the sky of a panorama; `permissive` also trusts either reading near the zenith."""
        if erp.ndim != 3 or erp.shape[0] != 3 or erp.shape[2] != 2 * erp.shape[1]:
            raise DepthInputError(f"erp must be (3, H, 2H), got {tuple(erp.shape)}")
        chw = erp.detach().float().clamp(0.0, 1.0).to(self.device)
        nadir = nadir_weight(chw.shape[-1], chw.shape[-2], chw.device)
        upright = self.surface_probability(chw)
        rotated = unrotate_map(self.surface_probability(rotate_panorama(chw)))
        probability = (1 - nadir) * upright + nadir * rotated
        if permissive:
            zenith = nadir.flip(0)
            probability = (1 - zenith) * probability + zenith * torch.minimum(upright, rotated)
        mask = filter_components(probability < threshold, probability)
        return SkyPrediction(validity=probability.clamp(0.0, 1.0), mask=mask)
