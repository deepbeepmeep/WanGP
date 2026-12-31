# Adapted from Sperid Labs Corp., https://github.com/speridlabs/mundus-dev/tree/362d9308504e5ca032cf6632296aaa4991a10598 (see LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fast cubemap sampling and surfel construction, with linear scales and opacity for WanGP."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor

from shared.mesh3d.gaussian_shell import HELPER_ALPHA, SKY_ALPHA
from shared.mesh3d.splats import SH_C0, splats_opencv_to_gltf
from shared.utils.phase_progress import check_abort
from .surface import Geometry


def complete_distance(x: Geometry) -> Tensor:
    """Return the distances with the sky put far behind what surrounds it, and holes filled smoothly."""
    distance = x.distance.float()
    valid = x.valid & distance.isfinite() & (distance > 0)
    if valid.all():
        return distance
    if not valid.any():
        raise ValueError("No visible surface was found in the panorama.")

    size = min(256, x.height), min(512, x.width)
    coverage = _pool(valid.float(), size)
    log_sum = _pool(torch.where(valid, distance, 1.0).log(), size)
    logs = log_sum / coverage.clamp_min(torch.finfo(torch.float32).tiny)
    known = coverage > 0
    if x.sky_mask.any():
        zenith = torch.quantile(logs[known], 0.99) + math.log(7)
        seeds = torch.where(known, logs + math.log(1.02), zenith)
        cone = _cone(seeds.minimum(zenith))
        for _ in range(3):
            check_abort()
            cone = _blur(cone)
        cone = _cone(cone)
        sky_support = _blur(_pool(x.sky_mask.float(), size)) > 0
        logs = torch.where(sky_support, cone, logs)
        known = known | sky_support
    if not known.all():
        logs = _fill_holes(logs, known)
    completed = _resize(logs, (x.height, x.width)).exp().clamp_max(torch.finfo(torch.float32).max)
    return torch.where(valid, distance, completed)


def _cone(seeds: Tensor) -> Tensor:
    height, width = seeds.shape
    rows = torch.arange(height, device=seeds.device, dtype=seeds.dtype)
    horizontal = ((rows + 0.5) * (math.pi / height)).sin() * (2 * height / width)
    values = _meridians(seeds)
    values[0] = values[0].amin()
    values[-1] = values[-1].amin()
    for level in range((width // 2).bit_length()):
        check_abort()
        step = 1 << level
        nearby = values.roll(step, 1).minimum(values.roll(-step, 1))
        values = values.minimum(nearby + horizontal[:, None] * (0.05 * step))

    return _meridians(values)


def _meridians(seeds: Tensor) -> Tensor:
    values = seeds
    for level in range((seeds.shape[0] - 1).bit_length()):
        check_abort()
        step = 1 << level
        above = F.pad(values[:-step], (0, 0, step, 0), value=math.inf)
        below = F.pad(values[step:], (0, 0, 0, step), value=math.inf)
        values = values.minimum(above.minimum(below) + step * 0.05)
    return values


def _fill_holes(logs: Tensor, fixed: Tensor) -> Tensor:
    height, width = logs.shape
    if height == width == 1:
        return logs
    size = (height + 1) // 2, (width + 1) // 2
    coverage = _pool(fixed.float(), size)
    coarse = _pool(torch.where(fixed, logs, 0.0), size) / coverage.clamp_min(1e-6)
    estimate = _resize(_fill_holes(coarse, coverage > 0), (height, width))
    values = torch.where(fixed, logs, estimate)
    for _ in range(12):
        check_abort()
        neighbors = values.roll(1, 1) + values.roll(-1, 1)
        neighbors[1:] += values[:-1]
        neighbors[:-1] += values[1:]
        neighbors[0] += values[0]
        neighbors[-1] += values[-1]
        values = torch.where(fixed, logs, neighbors * 0.25)
    return values


def _blur(values: Tensor) -> Tensor:
    horizontal = (values + values.roll(1, 1) + values.roll(-1, 1)) / 3
    vertical = torch.cat((horizontal[:1], horizontal, horizontal[-1:]))
    return (vertical[:-2] + horizontal + vertical[2:]) / 3


def _pool(values: Tensor, size: tuple[int, int]) -> Tensor:
    if values.shape == size:
        return values
    return F.adaptive_avg_pool2d(values[None], size)[0]


def _resize(values: Tensor, size: tuple[int, int]) -> Tensor:
    if values.shape == size:
        return values
    height, width = size
    columns = torch.arange(width, device=values.device, dtype=values.dtype)
    position = (columns + 0.5) * (values.shape[1] / width) - 0.5
    left = position.floor().long()
    right = (left + 1) % values.shape[1]
    wrapped = torch.lerp(values[:, left], values[:, right], position - left)
    return F.interpolate(wrapped[None, None], (height, width), mode="bilinear", align_corners=False)[0, 0]


TAN: Final = 1.02041


@dataclass(frozen=True, slots=True)
class Cube:
    """Rays, distances, colours and sky on the six faces."""

    rays: Tensor
    radius: Tensor
    rgb: Tensor
    sky: Tensor

    @property
    def face(self) -> int:
        """Side of a face, in samples."""
        return self.radius.shape[1]

    @property
    def texel(self) -> float:
        """Width of a sample at distance one."""
        return 2 * TAN / self.face


def sample_cube(geometry: Geometry, budget: int) -> Cube:
    """Read a geometry on a cube with about `budget` samples."""
    rays = cube_rays(math.ceil(math.sqrt(budget / 6)), geometry.distance.device)
    longitude = torch.atan2(rays[..., 0], rays[..., 2])
    col = (0.5 + longitude / math.tau).remainder(1) * geometry.width
    row = (-rays[..., 1]).clamp(-1, 1).acos() * (geometry.height / math.pi)
    nearest = row.long().clamp_max(geometry.height - 1), col.long().remainder(geometry.width)
    radius = complete_distance(geometry)[nearest]
    return Cube(rays, radius, _bilinear(geometry.rgb.float(), row, col), geometry.sky_mask[nearest])


def cube_rays(face: int, device: torch.device) -> Tensor:
    """Return the unit ray of each sample; the faces overlap a little."""
    centers = (torch.arange(face, device=device, dtype=torch.float32) - (face - 1) / 2) * (2 * TAN / face)
    vertical, horizontal = torch.meshgrid(centers, centers, indexing="ij")
    local = F.normalize(torch.stack([horizontal, vertical, torch.ones_like(vertical)], -1), dim=-1)
    right, down, front = local.unbind(-1)
    return torch.stack(
        [
            local,
            torch.stack([front, down, -right], -1),
            torch.stack([-right, down, -front], -1),
            torch.stack([-front, down, right], -1),
            torch.stack([right, -front, down], -1),
            torch.stack([right, front, -down], -1),
        ]
    )


def surface_indices(face: int, count: int, device: torch.device) -> Tensor:
    """Choose `count` samples, dropping them evenly along the borders of the faces, where they overlap."""
    total = 6 * face**2
    surplus = total - count
    if not surplus:
        return torch.arange(total, device=device)
    keep = torch.ones(total, device=device, dtype=torch.bool)
    depth = 0
    while surplus:
        side = face - 2 * depth - 1
        length = 24 * side
        removed = min(length, surplus)
        positions = (2 * torch.arange(removed, device=device) + 1) * length // (2 * removed)
        block = positions // (4 * side)
        offset = torch.arange(side, device=device) + depth
        end = face - depth - 1
        perimeter = torch.cat(
            [
                depth * face + offset,
                offset * face + end,
                end * face + face - 1 - offset,
                (face - 1 - offset) * face + depth,
            ]
        )
        keep[block * face**2 + perimeter[positions % (4 * side)]] = False
        surplus -= removed
        depth += 1
    return keep.nonzero().flatten()


def _bilinear(rgb: Tensor, row: Tensor, col: Tensor) -> Tensor:
    height, width = rgb.shape[:2]
    vertical = (row - 0.5).clamp(0, height - 1)
    horizontal = col - 0.5
    top = vertical.long()
    bottom = (top + 1).clamp_max(height - 1)
    left = horizontal.floor().long()
    right = (left + 1) % width
    weight = (horizontal - left).unsqueeze(-1)
    upper = torch.lerp(rgb[top, left], rgb[top, right], weight)
    lower = torch.lerp(rgb[bottom, left], rgb[bottom, right], weight)
    return torch.lerp(upper, lower, (vertical - top).unsqueeze(-1))


EIGH_BATCH = 8192


@dataclass(frozen=True, slots=True)
class Surfels:
    """Splats before they are packed, with the depth step beside each."""

    means: Tensor
    scales: Tensor
    quats: Tensor
    opacity: Tensor
    rgb: Tensor
    jump: Tensor


def surfels(cube: Cube) -> Surfels:
    """Return a disc for each sample, as wide as the space it covers and lying on its surface.

    Beside a depth step the disc grows along the ray and turns more transparent.
    """
    points = cube.rays * cube.radius[..., None]
    logs = cube.radius.log()
    horizontal, jump_u = _tangent(cube, points, logs, 2)
    vertical, jump_v = _tangent(cube, points, logs, 1)
    jump = torch.maximum(jump_u, jump_v)
    normal = F.normalize(torch.linalg.cross(horizontal, vertical), dim=-1)
    normal = torch.where((normal * cube.rays).sum(-1, keepdim=True) > 0, -normal, normal)
    first = F.normalize(horizontal, dim=-1)
    second = torch.linalg.cross(normal, first)
    axes = torch.stack([first, second, normal], -1).view(-1, 3, 3)

    foot = cube.radius * cube.texel
    cap = (6 - 10 * jump).clamp(2, 5).masked_fill(cube.sky, torch.inf) * foot
    width = (0.8 * horizontal.norm(dim=-1)).clamp(0.3 * foot, cap)
    height = (0.8 * (vertical * second).sum(-1).abs()).clamp(0.3 * foot, cap)
    scales = torch.stack([width, height, 1e-4 * cube.radius], -1).view(-1, 3)
    opacity = torch.where(cube.sky, SKY_ALPHA, 1.0).flatten()

    indices = ((jump > 0.01) & ~cube.sky).flatten().nonzero().flatten()
    for batch in indices.split(EIGH_BATCH):
        check_abort()
        if not batch.numel():
            break
        needle = (0.5 + 10 * jump.flatten()[batch].pow(0.6)).clamp_max(5)
        radial = cube.rays.view(-1, 3)[batch] * (needle * foot.flatten()[batch])[:, None]
        axes[batch], scales[batch] = _add_radial(axes[batch], scales[batch], radial)
        opacity[batch] = 1 / (1 + (needle / 5).pow(1.5))
    return Surfels(points.view(-1, 3), scales, quaternion(axes), opacity, cube.rgb.reshape(-1, 3), jump)


def quaternion(axes: Tensor) -> Tensor:
    """Return the unit quaternions (w, x, y, z) of rotation matrices."""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = axes.flatten(1).unbind(-1)
    real = 1 + xx + yy + zz
    first = 1 + xx - yy - zz
    second = 1 - xx + yy - zz
    third = 1 - xx - yy + zz
    pivot = torch.stack([real, first, second, third], -1).argmax(-1)
    candidates = torch.stack(
        [
            torch.stack([real, zy - yz, xz - zx, yx - xy], -1),
            torch.stack([zy - yz, first, xy + yx, xz + zx], -1),
            torch.stack([xz - zx, xy + yx, second, yz + zy], -1),
            torch.stack([yx - xy, xz + zx, yz + zy, third], -1),
        ],
        1,
    )
    return F.normalize(candidates[torch.arange(len(axes), device=axes.device), pivot], dim=-1)


def _tangent(cube: Cube, points: Tensor, logs: Tensor, axis: int) -> tuple[Tensor, Tensor]:
    differences = points.diff(dim=axis)
    jumps = logs.diff(dim=axis).abs()
    interior = jumps.shape[axis] - 1
    backward = jumps.narrow(axis, 0, interior)
    forward = jumps.narrow(axis, 1, interior)
    sky = cube.sky
    before = sky.narrow(axis, 0, interior)
    after = sky.narrow(axis, 2, interior)
    one_sided = sky.narrow(axis, 1, interior) & (before ^ after)
    use_forward = torch.where(one_sided, after, forward <= backward)
    middle = torch.where(
        use_forward[..., None],
        differences.narrow(axis, 1, interior),
        differences.narrow(axis, 0, interior),
    )
    tangent = torch.cat([differences.narrow(axis, 0, 1), middle, differences.narrow(axis, -1, 1)], axis)
    jump = torch.cat([jumps.narrow(axis, 0, 1), torch.maximum(backward, forward), jumps.narrow(axis, -1, 1)], axis)
    supported = torch.cat([sky.narrow(axis, 1, 1), before | after, sky.narrow(axis, -2, 1)], axis)
    rays = cube.rays.diff(dim=axis)
    same_depth = torch.cat([rays, rays.narrow(axis, -1, 1)], axis) * cube.radius[..., None]
    return torch.where((sky & ~supported)[..., None], same_depth, tangent), jump


def _add_radial(axes: Tensor, scales: Tensor, radial: Tensor) -> tuple[Tensor, Tensor]:
    basis = torch.cat([axes * scales[:, None], radial[:, :, None]], dim=-1)
    eigenvalues, vectors = torch.linalg.eigh(basis @ basis.mT)
    vectors[:, :, 0] = torch.linalg.cross(vectors[:, :, 1], vectors[:, :, 2])
    return vectors, eigenvalues.clamp_min(1e-16).sqrt()


def build_splats(geometry, budget=math.isqrt(2_000_000) ** 2):
    cube = sample_cube(geometry, budget)
    check_abort()
    disks = surfels(cube)
    helpers = _fillers(cube, disks.jump, budget)
    keep = surface_indices(cube.face, budget - len(helpers.means), cube.radius.device)
    rgb = torch.cat([disks.rgb[keep], helpers.rgb])
    opacity = torch.cat([disks.opacity[keep], helpers.means.new_full((len(helpers.means),), HELPER_ALPHA)])
    return splats_opencv_to_gltf(dict(means=torch.cat([disks.means[keep], helpers.means]),
                                     scales=torch.cat([disks.scales[keep], helpers.scales]),
                                     rotations=torch.cat([disks.quats[keep], helpers.quats]), opacities=opacity,
                                     sh_dc=(rgb - 0.5) / SH_C0, sh_rest=None, sh_degree=0))


@dataclass(frozen=True, slots=True)
class _Fillers:
    means: Tensor
    scales: Tensor
    quats: Tensor
    rgb: Tensor


def _fillers(cube: Cube, jump: Tensor, budget: int) -> _Fillers:
    candidates = ((jump > 0.05) & ~cube.sky).flatten().nonzero().flatten()
    count = min(round(0.004 * budget), len(candidates) // 2)
    if not count:
        empty = cube.radius.new_empty((0, 3))
        return _Fillers(empty, empty, cube.radius.new_empty((0, 4)), empty)

    positions = (2 * torch.arange(count, device=jump.device) + 1) * len(candidates) // (2 * count)
    selected = candidates[positions]
    neighbors = _neighbors(selected, cube.face)
    radius = cube.radius.flatten()
    current = radius[selected]
    jumps = (radius[neighbors].log() - current.log()[:, None]).abs()
    other = neighbors.gather(1, jumps.argmax(dim=1, keepdim=True)).flatten()
    gap = radius[other] - current
    color = cube.rgb.reshape(-1, 3)[torch.where(gap > 0, other, selected)]
    near_sky = F.max_pool2d(cube.sky.float(), 3, 1, 1).flatten()[selected]
    cap = torch.where(near_sky.bool(), 0.3, 2.0) * current
    bounded = gap.clamp(-cap, cap)
    midpoint = current + 0.5 * bounded
    foot = midpoint * cube.texel
    radial = torch.maximum(0.4 * bounded.abs(), 0.5 * foot)
    scales = torch.stack([radial, 4 * foot, 4 * foot], -1)
    rays = cube.rays.view(-1, 3)[selected]
    reference = F.one_hot(rays.abs().argmin(-1), num_classes=3).float()
    tangent = F.normalize(torch.linalg.cross(rays, reference), dim=-1)
    axes = torch.stack([rays, tangent, torch.linalg.cross(rays, tangent)], -1)
    return _Fillers(rays * midpoint[:, None], scales, quaternion(axes), color)


def _neighbors(indices: Tensor, face: int) -> Tensor:
    row = indices // face % face
    col = indices % face
    return torch.stack(
        [
            indices - face * (row > 0),
            indices + face * (row < face - 1),
            indices - (col > 0).long(),
            indices + (col < face - 1).long(),
        ],
        -1,
    )
