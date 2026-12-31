# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Merging backing splats that share a cell."""

import torch
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.train.shell_grid import Level

SUBDIVIDE = 2
MERGE_BLOCK = 2
SplatRows = dict[str, Tensor]


def _merged(level: Level, colours: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    grid, cells = level.grid, level.cells
    blocks = torch.div(cells, MERGE_BLOCK, rounding_mode="floor")
    span = [(size + MERGE_BLOCK - 1) // MERGE_BLOCK for size in grid.shape]
    key = (blocks[:, 0] * span[1] + blocks[:, 1]) * span[2] + blocks[:, 2]
    unique, inverse = torch.unique(key, return_inverse=True)
    members = torch.bincount(inverse, minlength=len(unique))
    complete = members == MERGE_BLOCK**3
    merged = complete[inverse]
    total = torch.zeros((len(unique), 3), device=cells.device).index_add_(0, inverse[merged], colours[merged])
    whole = unique[complete]
    corner = torch.stack([whole // (span[1] * span[2]), whole // span[2] % span[1], whole % span[2]], -1)
    singles = grid.centres(cells[~merged])
    centres = torch.cat([singles, grid.centres(corner.float() * MERGE_BLOCK + (MERGE_BLOCK - 1) / 2)])
    sizes = torch.cat(
        [
            torch.full((len(singles),), grid.cell / 2, device=cells.device),
            torch.full((len(whole),), MERGE_BLOCK * grid.cell / 2, device=cells.device),
        ]
    )
    return centres, sizes, torch.cat([colours[~merged], total[complete] / MERGE_BLOCK**3])


def _coarsened(copies: SplatRows, cell: Tensor, centres: Tensor, size: float) -> SplatRows:
    if not len(cell):
        return copies
    part = (((copies["means"] - centres[cell]) / size + 0.5) * SUBDIVIDE).floor().clamp(0, SUBDIVIDE - 1).long()
    key = ((cell * SUBDIVIDE + part[:, 0]) * SUBDIVIDE + part[:, 1]) * SUBDIVIDE + part[:, 2]
    unique, inverse, members = torch.unique(key, return_inverse=True, return_counts=True)
    scales = copies["scales"].exp()
    alpha = copies["opacities"].reshape(-1).sigmoid()
    weight = alpha * scales.prod(-1) ** (2 / 3)
    total = torch.zeros(len(unique), device=cell.device).index_add_(0, inverse, weight).clamp_min(1e-30)

    def average(values: Tensor) -> Tensor:
        dims = [1] * (values.dim() - 1)
        sums = torch.zeros((len(unique), *values.shape[1:]), device=cell.device)
        sums.index_add_(0, inverse, weight.view(-1, *dims) * values)
        return sums / total.view(-1, *dims)

    mean = average(copies["means"])
    rotation = _rotations(copies["quats"])
    offset = copies["means"] - mean[inverse]
    spread = rotation @ torch.diag_embed(scales.square()) @ rotation.transpose(1, 2)
    covariance = average(spread + offset[:, :, None] * offset[:, None, :])
    axes, quats = _axes(covariance)
    clear = torch.zeros_like(total).index_add_(0, inverse, torch.log1p(-alpha.clamp(max=0.999)))
    opacity = (1 - clear.exp()).clamp(1e-4, 0.999)
    merged = {
        "means": mean,
        "scales": axes,
        "quats": quats,
        "opacities": (opacity / (1 - opacity)).log().view(-1, *copies["opacities"].shape[1:]),
        "sh0": average(copies["sh0"]),
        "shN": average(copies["shN"]),
    }
    single = torch.nonzero(members[inverse] == 1)[:, 0]
    for name, value in merged.items():
        value[inverse[single]] = copies[name][single].to(value.dtype)
    return {name: merged[name].to(copies[name].dtype) for name in copies}


def _axes(covariance: Tensor) -> tuple[Tensor, Tensor]:
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu().double())
    values, vectors = eigenvalues.to(covariance), eigenvectors.to(covariance)
    mirrored = torch.linalg.det(vectors) < 0
    vectors[mirrored, :, 2] *= -1
    return values.clamp_min(1e-12).sqrt().log(), _quaternions(vectors)


def _rotations(quats: Tensor) -> Tensor:
    real, first, second, third = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (second * second + third * third),
            2 * (first * second - real * third),
            2 * (first * third + real * second),
            2 * (first * second + real * third),
            1 - 2 * (first * first + third * third),
            2 * (second * third - real * first),
            2 * (first * third - real * second),
            2 * (second * third + real * first),
            1 - 2 * (first * first + second * second),
        ],
        -1,
    ).view(-1, 3, 3)


def _quaternions(matrices: Tensor) -> Tensor:
    xx, xy, xz, yx, yy, yz, zx, zy, zz = matrices.flatten(1).unbind(-1)
    trace = xx + yy + zz
    candidates = torch.stack(
        [
            torch.stack([1 + trace, zy - yz, xz - zx, yx - xy], -1),
            torch.stack([zy - yz, 1 + xx - yy - zz, xy + yx, xz + zx], -1),
            torch.stack([xz - zx, xy + yx, 1 - xx + yy - zz, yz + zy], -1),
            torch.stack([yx - xy, xz + zx, yz + zy, 1 - xx - yy + zz], -1),
        ],
        1,
    )
    best = torch.stack([trace, xx, yy, zz], -1).argmax(-1)
    return F.normalize(candidates[torch.arange(len(matrices), device=matrices.device), best], dim=-1)
