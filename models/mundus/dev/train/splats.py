# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The splats a fit starts from."""

from __future__ import annotations

import math
from shared.mesh3d.splats import SH_C0

import torch

from models.mundus.dev.train import constants

def create_splats(
    positions: torch.Tensor,
    colors: torch.Tensor,
    normals: torch.Tensor,
    *,
    sh_degree: int = constants.FORNAX_SH_DEGREE,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    flat_ratio: float = 0.1,
    generator=None,
) -> torch.nn.ParameterDict:
    """Make flat splats at some points, facing their normals, as large as the space between them."""

    count = len(positions)
    scales = torch.log(neighbour_spacing(positions) * init_scale).unsqueeze(-1).repeat(1, 3)
    quats = torch.rand((count, 4), device=positions.device, generator=generator)
    valid = normals.norm(dim=-1) > 0.5
    if bool(valid.any()):
        oriented = torch.nn.functional.normalize(normals[valid], dim=-1)
        w = (1.0 + oriented[:, 2]).clamp(min=0.0)
        quat = torch.stack([w, -oriented[:, 1], oriented[:, 0], torch.zeros_like(w)], dim=-1)
        quat[oriented[:, 2] < -0.999] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=positions.device)
        quats[valid] = torch.nn.functional.normalize(quat, dim=-1)
        scales[valid, 2] += math.log(flat_ratio)
    bands = (sh_degree + 1) ** 2
    sh = torch.zeros((count, bands, 3), device=positions.device)
    sh[:, 0, :] = (colors - 0.5) / SH_C0
    return torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(positions.clone()),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(quats),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((count,), init_opacity, device=positions.device))),
            "sh0": torch.nn.Parameter(sh[:, :1, :].clone()),
            "shN": torch.nn.Parameter(sh[:, 1:, :].clone()),
        }
    )


def neighbour_spacing(positions: torch.Tensor) -> torch.Tensor:
    """Return the mean distance of each point to its nearest neighbours."""
    from scipy.spatial import cKDTree
    from shared.utils.phase_progress import check_abort
    check_abort()
    xyz = positions.detach().cpu().numpy()
    tree = cKDTree(xyz)
    parts = []
    for start in range(0, len(xyz), 262144):
        check_abort()
        distances = tree.query(xyz[start:start+262144], k=4, workers=8)[0]
        parts.append(torch.from_numpy(distances[:, 1:]).float().square().mean(1).sqrt())
    return torch.cat(parts).clamp_min_(1e-7).to(positions.device)
