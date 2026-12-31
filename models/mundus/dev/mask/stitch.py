# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The holes of the cube faces, as one hole on the panorama."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from models.mundus.dev.generate.erp import erp_to_faces
from models.mundus.dev.mask.fill import COMPONENT_ALPHA_THRESHOLD, close_islands, fill_hole_mask
from models.mundus.dev.render.erp import stitch_cubemap_fields
from models.mundus.dev.render.types import RenderBundle, RenderedPanorama

STITCHED_MASK_THRESHOLD = 0.3


def face_fill_masks(bundles: list[RenderBundle]) -> list[np.ndarray]:
    """Return the holes of each face."""

    def face_mask(bundle: RenderBundle) -> np.ndarray:
        return fill_hole_mask(np.asarray(bundle.alpha)) | ~(np.isfinite(bundle.depth) & (bundle.depth > 0))

    with ThreadPoolExecutor(len(bundles)) as pool:
        return list(pool.map(face_mask, bundles))


def stitch_fill_mask(
    bundles: list[RenderBundle],
    height: int,
    *,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, list[np.ndarray], list[np.ndarray]]:
    """Return the hole of the panorama, the holes of each face and the islands that were closed."""
    per_face = face_fill_masks(bundles)
    mask_faces = torch.from_numpy(np.stack(per_face))[:, None].to(device).float()
    c2w = torch.from_numpy(np.stack([bundle.c2w for bundle in bundles])).to(device)
    intrinsics = torch.from_numpy(np.stack([bundle.K for bundle in bundles])).to(device)
    (erp_mask,), covered = stitch_cubemap_fields((mask_faces,), ("nearest",), c2w, intrinsics, height)
    hole = ((erp_mask[0] > STITCHED_MASK_THRESHOLD) | ~covered).cpu().numpy()
    closed = close_islands(hole)
    filled = torch.from_numpy(closed & ~hole).to(device).float()[None].expand(3, -1, -1)
    islands = erp_to_faces(bundles, filled)[:, 0] > 0.5
    return torch.from_numpy(closed).to(device), per_face, list(islands.cpu().numpy())


def known_canvas(known: RenderedPanorama, hole: torch.Tensor) -> torch.Tensor:
    """Return the panorama of what is known, black in the hole."""
    device = hole.device
    colour = (known.rgb.to(device) / known.alpha.to(device).clamp(COMPONENT_ALPHA_THRESHOLD, 1.0)[None]).clamp(0, 1)
    return colour.permute(1, 2, 0) * (~hole).unsqueeze(-1)
