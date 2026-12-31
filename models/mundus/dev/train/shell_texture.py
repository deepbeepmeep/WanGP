# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Where the backing takes its texture from: the nearest part of the scene that continues it."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from scipy.spatial import KDTree
from torch import Tensor
from shared.utils.phase_progress import check_abort

from models.mundus.dev.train.shell_grid import Level

OFFSETS = 64
OFFSET_STEP = 2
TONE_BLUR = 2
SMOOTH_WEIGHT = 0.5
SMOOTH_ROUNDS = 10
TILES = 16
PLAIN_DISTANCE = 0.35
STEPS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


@dataclass(frozen=True, slots=True)
class Sources:
    """The cells to copy from, their colours, the floor and the shifts that are tried."""

    filled: Tensor
    blurred: Tensor
    floor: Tensor | None
    shifts: Tensor


def origins(level: Level, filled: Tensor, tone: Tensor) -> tuple[Tensor, Tensor]:
    """Return the cell each backing cell copies, and which ones get a plain colour instead."""
    grid, cells = level.grid, level.cells
    width = 2 * TONE_BLUR + 1
    colour = tone.permute(3, 0, 1, 2) * filled
    weight = F.avg_pool3d(filled.float()[None, None], width, 1, TONE_BLUR)[0]
    blurred = F.avg_pool3d(colour[None], width, 1, TONE_BLUR)[0] / weight.clamp_min(1e-6)
    del colour, weight
    floor = grid.ground_row(level.height).clamp(0, grid.shape[1] - 1)
    across, along = torch.nonzero(level.floor, as_tuple=True)
    row = floor[across, along]
    held = filled[across, row, along] | filled[across, (row - 1).clamp_min(0), along]
    held |= filled[across, (row + 1).clamp(max=grid.shape[1] - 1), along]
    seen_ground = torch.stack([across, row, along], -1)[held]
    origin = cells.clone()
    plain = torch.ones(len(cells), dtype=torch.bool, device=cells.device)
    for group, seen, height in ((level.ground, seen_ground, floor), (~level.ground, torch.nonzero(filled), None)):
        if not len(seen) or not bool(group.any()):
            continue
        shifts = _offsets(cells[group], seen)
        if not len(shifts):
            continue
        sources = Sources(filled, blurred, height, shifts)
        origin[group], plain[group] = _shifted(cells[group], level.background[group], sources)
    return origin, plain


def _offsets(cells: Tensor, seen: Tensor) -> Tensor:
    _, nearest = KDTree(seen.cpu().numpy(), leafsize=16).query(cells.cpu().numpy(), k=1, workers=-1)
    reach = 2 * (seen[torch.from_numpy(nearest).to(cells.device)] - cells)[:, [0, 2]]
    shifts = torch.div(reach, OFFSET_STEP, rounding_mode="floor") * OFFSET_STEP
    shifts = shifts[(shifts != 0).any(-1)]
    unique, counts = torch.unique(shifts, dim=0, return_counts=True)
    return unique[counts.argsort(descending=True)[:OFFSETS]]


def _shifted(cells: Tensor, guide: Tensor, sources: Sources) -> tuple[Tensor, Tensor]:
    shifts = sources.shifts
    shape = len(cells), len(shifts)
    cost = torch.full(shape, math.inf, device=cells.device)
    rows = torch.empty(shape, dtype=torch.int32, device=cells.device)
    times = torch.empty(shape, dtype=torch.uint8, device=cells.device)
    for start in range(0, len(cells), 1 << 18):
        check_abort()
        chunk = slice(start, start + (1 << 18))
        found, repeat, tones = _matches(cells[chunk], sources)
        cost[chunk] = torch.where(found >= 0, (tones - guide[chunk, None]).square().sum(-1), cost[chunk])
        rows[chunk], times[chunk] = found, repeat
        del found, repeat, tones
    links = _links(cells, sources.filled.shape)
    plain = _plain(cost, links, sources.floor is not None)
    label = _labels(cost, links, cells, ~plain)
    repeat = times.gather(1, label[:, None])[:, 0]
    row = rows.gather(1, label[:, None])[:, 0]
    across = cells[:, 0] + repeat * shifts[label, 0]
    along = cells[:, 2] + repeat * shifts[label, 1]
    origin = torch.stack([across, row, along], -1)
    origin[plain] = cells[plain]
    return origin, plain


def _matches(cells: Tensor, sources: Sources) -> tuple[Tensor, Tensor, Tensor]:
    width, height, depth = sources.filled.shape
    shifts = sources.shifts
    found = torch.full((len(cells), len(shifts)), -1, dtype=torch.long, device=cells.device)
    repeat = torch.ones_like(found)
    for tile in range(1, (TILES if sources.floor is not None else 1) + 1):
        across = cells[:, 0, None] + tile * shifts[None, :, 0]
        along = cells[:, 2, None] + tile * shifts[None, :, 1]
        inside = (across >= 0) & (across < width) & (along >= 0) & (along < depth)
        across, along = across.clamp(0, width - 1), along.clamp(0, depth - 1)
        base = sources.floor[across, along] if sources.floor is not None else cells[:, 1, None].expand_as(across)
        for lift in (0, -1, 1):
            row = base + lift
            hit = inside & (found < 0) & (row >= 0) & (row < height)
            hit &= sources.filled[across, row.clamp(0, height - 1), along]
            found = torch.where(hit, row, found)
            repeat = torch.where(hit, tile, repeat)
        if bool((found >= 0).all()):
            break
    across = (cells[:, 0, None] + repeat * shifts[None, :, 0]).clamp(0, width - 1)
    along = (cells[:, 2, None] + repeat * shifts[None, :, 1]).clamp(0, depth - 1)
    tones = sources.blurred[:, across, found.clamp_min(0), along].permute(1, 2, 0)
    return found, repeat, tones


def _links(cells: Tensor, shape: torch.Size) -> list[Tensor]:
    padded = torch.full(tuple(size + 2 for size in shape), -1, dtype=torch.long, device=cells.device)
    padded[(cells + 1).unbind(-1)] = torch.arange(len(cells), device=cells.device)
    return [padded[(cells + 1 + step).unbind(-1)] for step in torch.tensor(STEPS, device=cells.device)]


def _plain(cost: Tensor, links: list[Tensor], ground: bool) -> Tensor:
    reachable = torch.isfinite(cost).any(1)
    if ground:
        return ~reachable
    plain = cost.min(1).values > PLAIN_DISTANCE**2
    for _ in range(SMOOTH_ROUNDS):
        check_abort()
        votes = torch.zeros_like(plain, dtype=torch.float32)
        for link in links:
            votes += torch.where(link >= 0, plain[link.clamp_min(0)].float() * 2 - 1, 0)
        plain = torch.where(votes != 0, votes > 0, plain) | ~reachable
    return plain


def _labels(cost: Tensor, links: list[Tensor], cells: Tensor, textured: Tensor) -> Tensor:
    label = cost.argmin(1)
    if not bool(textured.any()):
        return label
    weight = SMOOTH_WEIGHT * float(cost[torch.isfinite(cost) & textured[:, None]].median())
    parity = (cells.sum(1) % 2).bool()
    neighbours = [torch.where(textured[link.clamp_min(0)], link, -1) for link in links]
    degree = torch.stack([link >= 0 for link in neighbours]).sum(0).float()
    for _ in range(SMOOTH_ROUNDS):
        check_abort()
        for side in (False, True):
            agree = torch.zeros_like(cost)
            for link in neighbours:
                agree.scatter_add_(1, label[link.clamp_min(0)][:, None], (link >= 0).float()[:, None])
            best = (cost + weight * (degree[:, None] - agree)).argmin(1)
            label = torch.where((parity == side) & textured, best, label)
    return label
