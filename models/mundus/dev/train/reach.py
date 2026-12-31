# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Keeping the backing of hidden parts only where someone could see it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

from models.mundus.dev.common import MIN_OPACITY
from models.mundus.dev.train.sweep import World, opacity_mask
from models.mundus.dev.train.sweep_path import cube_poses, walk_positions

if TYPE_CHECKING:
    from models.mundus.dev.train.corpus import View

FACE_RES = 384
REACH = 2.0
RISE = 0.35
CLEARANCE = 0.06
CANDIDATES = 60_000
VIEWPOINTS = 40
SHOWS = 0.1
NEIGHBOUR = 0.015


@torch.inference_mode(False)
@torch.no_grad()
def shell_within_reach(splats: nn.ParameterDict, added: int, views: list[View]) -> nn.ParameterDict:
    """Drop the added splats that show from nowhere near the walk."""
    if not added:
        return splats
    count = len(splats["means"])
    first = count - added
    world = World.of(splats, MIN_OPACITY)
    walk = torch.as_tensor(walk_positions(views), dtype=torch.float32, device=world.means.device)
    shown = torch.zeros(len(world.means), device=world.means.device)
    for place in _spread(torch.cat([walk, _free(world, walk)]), VIEWPOINTS):
        for pose in cube_poses(place):
            shown += _shares(world, pose)
    del world
    weight = torch.zeros(count, device=shown.device)
    weight[opacity_mask(splats, MIN_OPACITY)] = shown
    keep = torch.ones(count, dtype=torch.bool, device=shown.device)
    keep[first:] = _with_neighbours(splats["means"].detach()[first:], weight[first:] > SHOWS)
    return nn.ParameterDict(
        {key: nn.Parameter(value.detach()[keep], requires_grad=False) for key, value in splats.items()}
    )


def _rasterize(world: World, pose: Tensor, colours: Tensor, mode: Literal["RGB", "ED"]) -> Tensor:
    from shared.mesh3d.gaussian_views import rasterization

    half = FACE_RES / 2
    intrinsics = torch.tensor([[half, 0, half], [0, half, half], [0, 0, 1]], device=pose.device)
    return rasterization(
        means=world.means,
        fixed=world.fixed,
        quats=world.quats,
        scales=world.scales,
        opacities=world.opacities,
        colors=colours,
        viewmats=torch.linalg.inv(pose)[None],
        Ks=intrinsics[None],
        width=FACE_RES,
        height=FACE_RES,
        packed=True,
        render_mode=mode,
    )[0][0]


@torch.enable_grad()
def _shares(world: World, pose: Tensor) -> Tensor:
    colours = torch.zeros((len(world.means), 1), device=pose.device, requires_grad=True)
    pixels = _rasterize(world, pose, colours.expand(-1, 3), "RGB")
    (gradient,) = torch.autograd.grad(pixels[..., 0].sum(), colours)
    return gradient[:, 0]


@torch.no_grad()
def _free(world: World, walk: Tensor) -> Tensor:
    low, high = walk.amin(0), walk.amax(0)
    margin = torch.tensor([REACH, RISE, REACH], device=walk.device)
    dice = torch.Generator(device=walk.device).manual_seed(0)
    sample = torch.rand((CANDIDATES, 3), generator=dice, device=walk.device)
    places = low - margin + sample * (high - low + 2 * margin)
    places = places[torch.cdist(places, walk).amin(1) < REACH]
    free = torch.zeros(len(places), dtype=torch.bool, device=walk.device)
    colours = torch.zeros((len(world.means), 3), device=walk.device)
    for stand in _spread(walk, VIEWPOINTS // 2):
        for pose in cube_poses(stand):
            depth = _rasterize(world, pose, colours, "ED")[..., 0]
            local = (places - pose[:3, 3]) @ pose[:3, :3]
            ahead = torch.nonzero(local[:, 2] > 1e-3)[:, 0]
            pixel = ((local[ahead, :2] / local[ahead, 2:] + 1) * FACE_RES / 2).floor().long()
            inside = ((pixel >= 0) & (pixel < FACE_RES)).all(-1)
            ahead, pixel = ahead[inside], pixel[inside]
            free[ahead] |= depth[pixel[:, 1], pixel[:, 0]] > local[ahead, 2] + CLEARANCE
    return places[free]


def _spread(places: Tensor, count: int) -> Tensor:
    taken = [0]
    distance = (places - places[0]).norm(dim=-1)
    while len(taken) < min(count, len(places)):
        taken.append(int(distance.argmax()))
        distance = torch.minimum(distance, (places - places[taken[-1]]).norm(dim=-1))
    return places[taken]


def _with_neighbours(means: Tensor, shown: Tensor) -> Tensor:
    cells = ((means - means.amin(0)).double() / NEIGHBOUR).long() + 1
    span = cells.amax(0) + 2
    steps = torch.cartesian_prod(*[torch.arange(-1, 2, device=means.device)] * 3)
    keys = _key(cells, span)
    around = torch.unique(keys[shown])[:, None] + _key(steps, span)
    return torch.isin(keys, around.flatten())


def _key(cells: Tensor, span: Tensor) -> Tensor:
    return (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
