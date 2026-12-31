# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Building the backing from copies of the splats around it."""

import math

import torch
import torch.nn.functional as F
from scipy.spatial import KDTree
from torch import Tensor

from models.mundus.dev.train.shell_grid import SHELL_DEPTH, Level
from models.mundus.dev.train.shell_merge import SplatRows, _coarsened, _merged
from models.mundus.dev.train.shell_texture import STEPS, origins

BACKING = 1.0
OPACITY = 0.5
REACH_SIGMAS = 3
SH_C0 = 0.28209479177387814


def clone_shell(source: SplatRows, level: Level) -> SplatRows:
    """Return the backing splats of a grid: copies of nearby texture, and flat splats behind them."""
    copies, tone = _copies(source, level)
    centres, sizes, colours = _merged(level, tone)
    count = len(copies["means"])
    room, towards = _room(level, torch.cat([copies["means"], centres]))
    reach = REACH_SIGMAS * copies["scales"].amax(-1).exp()
    shrink = (room[:count] / reach).clamp(1e-12, 1).log()
    copies["scales"] = copies["scales"] + shrink[:, None]
    keep = room[:count] > 0
    scales, quats = _flat(BACKING * sizes, room[count:], towards[count:])
    opacity = math.log(OPACITY / (1 - OPACITY))
    backing = {
        "means": centres,
        "scales": scales,
        "quats": quats,
        "opacities": source["opacities"].new_full((len(centres), *source["opacities"].shape[1:]), opacity),
        "sh0": ((colours - 0.5) / SH_C0)[:, None].to(source["sh0"].dtype),
        "shN": source["shN"].new_zeros((len(centres), *source["shN"].shape[1:])),
    }
    return {key: torch.cat([backing[key], copies[key][keep]]) for key in source}


def _copies(source: SplatRows, level: Level) -> tuple[SplatRows, Tensor]:
    grid, device = level.grid, level.cells.device
    fits = source["scales"].amax(-1).exp() <= grid.cell / 2
    flat, inside = grid.flat(source["means"])
    members = torch.nonzero(inside)[:, 0]
    eligible = fits[members]
    flat, members = flat[eligible], members[eligible]
    order = torch.argsort(flat)
    flat, members = flat[order], members[order]
    count = torch.bincount(flat, minlength=math.prod(grid.shape))
    colours = 0.5 + SH_C0 * source["sh0"][members, 0].float()
    tone = torch.zeros((len(count), 3), device=device).index_add_(0, flat, colours) / count.clamp_min(1)[:, None]
    filled = count.view(grid.shape) > 0
    origin, plain = origins(level, filled, tone.view(*grid.shape, 3))
    origin_flat = grid.linear(origin)
    backing = torch.where(plain[:, None], level.background, tone[origin_flat])
    taken = torch.where(_outer(level, filled) & ~plain, count[origin_flat], 0)
    cell = torch.repeat_interleave(torch.arange(len(origin), device=device), taken)
    within = torch.arange(len(cell), device=device) - torch.repeat_interleave(taken.cumsum(0) - taken, taken)
    start = count.cumsum(0)[origin_flat] - count[origin_flat]
    picked = members[start[cell] + within]
    del tone, filled, count
    copies = {key: value[picked] for key, value in source.items()}
    copies["means"] = copies["means"] + ((level.cells - origin).float() * grid.cell)[cell]
    return _coarsened(copies, cell, grid.centres(level.cells), grid.cell), backing


def _outer(level: Level, filled: Tensor) -> Tensor:
    shell = torch.zeros_like(filled)
    shell[level.cells.unbind(-1)] = True
    space = F.pad(~shell & ~filled, (1, 1, 1, 1, 1, 1), value=1.0)
    outer = torch.zeros(len(level.cells), dtype=torch.bool, device=filled.device)
    for step in torch.tensor(STEPS, device=filled.device):
        outer |= space[(level.cells + 1 + step).unbind(-1)]
    return outer


def _flat(widths: Tensor, room: Tensor, towards: Tensor) -> tuple[Tensor, Tensor]:
    thickness = torch.minimum(widths, room.clamp_min(1e-6) / REACH_SIGMAS)
    scales = torch.stack([widths, widths, thickness], -1).log()
    quats = torch.cat(
        [
            1 + towards[:, 2:3],
            -towards[:, 1:2],
            towards[:, :1],
            torch.zeros_like(towards[:, :1]),
        ],
        -1,
    )
    flip = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=widths.device)
    quats = torch.where(quats.norm(dim=-1, keepdim=True) > 1e-6, quats, flip)
    return scales, F.normalize(quats, dim=-1)


def _room(level: Level, points: Tensor) -> tuple[Tensor, Tensor]:
    grid = level.grid
    shell = torch.zeros(grid.shape, dtype=torch.bool, device=points.device)
    shell[level.cells.unbind(-1)] = True
    around = F.max_pool3d(shell.float()[None, None], 2 * SHELL_DEPTH + 5, 1, SHELL_DEPTH + 2)[0, 0] > 0
    empty = grid.centres(torch.nonzero(level.seen & around))
    towards = torch.zeros_like(points)
    towards[:, 2] = 1
    if not len(empty):
        return torch.full((len(points),), math.inf, device=points.device), towards
    tree = KDTree(empty.cpu().numpy(), leafsize=16)
    distance, nearest = tree.query(points.cpu().numpy(), k=1, p=math.inf, workers=-1)
    way = empty[torch.from_numpy(nearest).to(points.device)] - points
    norm = way.norm(dim=-1, keepdim=True)
    towards = torch.where(norm > 0, way / norm.clamp_min(1e-12), towards)
    return torch.from_numpy(distance).float().to(points.device) - grid.cell / 2, towards
