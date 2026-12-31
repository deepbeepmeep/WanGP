# Adapted from Sperid Labs Corp., https://github.com/speridlabs/orb/tree/7202a2c46f8e310ea5c1b1ae79d804e1f7904028 (see LICENSE_Orb.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Orb's 42 cameras, equirectangular sampling and robust view-scale alignment."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from shared.utils.phase_progress import check_abort


@dataclass(frozen=True, slots=True)
class Rig:
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    fov_deg: float

    def __post_init__(self) -> None:
        if self.extrinsics.shape[1:] != (4, 4): raise ValueError("extrinsics must be (N, 4, 4)")
        if self.intrinsics.shape[1:] != (3, 3): raise ValueError("intrinsics must be (N, 3, 3)")

    def __len__(self) -> int:
        return int(self.extrinsics.shape[0])

    @property
    def rotations(self) -> torch.Tensor:
        return self.extrinsics[:, :3, :3]

    @property
    def forwards(self) -> torch.Tensor:
        return self.rotations[:, 2, :]

    def to(self, device: torch.device | str) -> Rig:
        return Rig(self.extrinsics.to(device), self.intrinsics.to(device), self.fov_deg)

    @staticmethod
    def look_at(directions: torch.Tensor, fov_deg: float) -> Rig:
        extrinsics = look_at_extrinsics(directions)
        intrinsics = intrinsics_from_fov(fov_deg).expand(len(directions), 3, 3).contiguous()
        return Rig(extrinsics, intrinsics, fov_deg)


def intrinsics_from_fov(fov_deg: float) -> torch.Tensor:
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2)
    return torch.tensor([[focal, 0.0, 0.5], [0.0, focal, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32, device="cpu")


def look_at_extrinsics(directions: torch.Tensor) -> torch.Tensor:
    forward = torch.nn.functional.normalize(directions.float(), dim=-1)
    up = forward.new_tensor([0.0, 0.0, 1.0]).expand_as(forward).clone()
    polar = forward[:, 2].abs() > 0.999
    up[polar] = forward.new_tensor([0.0, 1.0, 0.0])
    right = torch.nn.functional.normalize(torch.cross(forward, up, dim=-1), dim=-1)
    down = torch.cross(forward, right, dim=-1)
    extrinsics = torch.eye(4, device=forward.device).expand(len(forward), 4, 4).clone()
    extrinsics[:, 0, :3] = right
    extrinsics[:, 1, :3] = down
    extrinsics[:, 2, :3] = forward
    return extrinsics


ICOSPHERE_LEVELS = {12: 0, 42: 1, 162: 2, 642: 3}

def icosphere_rig(views: int = 42, fov_deg: float = 90.0) -> Rig:
    return Rig.look_at(icosphere_vertices(ICOSPHERE_LEVELS[views]), fov_deg)


def icosphere_vertices(subdivisions: int) -> torch.Tensor:
    vertices, faces = _icosahedron()
    points = list(vertices)
    for _ in range(subdivisions): faces = _subdivide(points, faces)
    return torch.stack(points)


def _subdivide(points: list[torch.Tensor], faces: list[list[int]]) -> list[list[int]]:
    midpoints: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in midpoints:
            midpoints[key] = len(points)
            points.append(torch.nn.functional.normalize((points[i] + points[j]) / 2, dim=0))
        return midpoints[key]

    next_faces: list[list[int]] = []
    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        next_faces += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return next_faces


def _icosahedron() -> tuple[torch.Tensor, list[list[int]]]:
    t = (1.0 + 5.0**0.5) / 2.0
    vertices = torch.tensor(
        [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
         [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
        dtype=torch.float64, device="cpu",
    )
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
        [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
        [8, 6, 7], [9, 8, 1],
    ]
    return torch.nn.functional.normalize(vertices, dim=-1), faces


def pixel_centers(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    u = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    v = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    return torch.stack([uu, vv], dim=-1)


def erp_directions(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    return erp_uv_to_directions(pixel_centers(width, height, device))


def erp_uv_to_directions(uv: torch.Tensor) -> torch.Tensor:
    theta = (1.0 - uv[..., 0]) * (2 * math.pi)
    phi = uv[..., 1] * math.pi
    sin_phi = torch.sin(phi)
    return torch.stack([sin_phi * torch.cos(theta), sin_phi * torch.sin(theta), torch.cos(phi)], dim=-1)


def directions_to_erp_uv(directions: torch.Tensor) -> torch.Tensor:
    d = F.normalize(directions, dim=-1)
    u = 1.0 - torch.remainder(torch.atan2(d[..., 1], d[..., 0]) / (2 * math.pi), 1.0)
    v = torch.acos(d[..., 2].clamp(-1.0, 1.0)) / math.pi
    return torch.stack([u, v], dim=-1)


def crop_size(panorama_width: int, fov_deg: float) -> int:
    crop = round(panorama_width * fov_deg / 360.0)
    crop = max(256, min(2048, crop))
    return max(32, (crop // 32) * 32)


def erp_pixel_grids(rig: Rig, crop: int, height: int, width: int) -> torch.Tensor:
    device = rig.extrinsics.device
    uv = pixel_centers(crop, crop, device)
    pixels = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1).reshape(-1, 3)
    cam_dirs = pixels @ torch.linalg.inv(rig.intrinsics).transpose(1, 2)
    world_dirs = cam_dirs @ rig.rotations
    suv = directions_to_erp_uv(world_dirs)
    grids = torch.stack([suv[..., 0] * width, suv[..., 1] * height], dim=-1)
    return grids.reshape(len(rig), crop, crop, 2)


def sample_panorama(chw: torch.Tensor, grids: torch.Tensor) -> torch.Tensor:
    _, height, width = chw.shape
    tiled = torch.cat([chw, chw, chw], dim=-1)[None].expand(grids.shape[0], -1, -1, -1)
    gx = (grids[..., 0] - 0.5 + width) / (3 * width - 1) * 2 - 1
    gy = (grids[..., 1] - 0.5) / (height - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(tiled, grid, mode="bilinear", padding_mode="border", align_corners=True)


@dataclass(frozen=True, slots=True)
class Views:
    distance: torch.Tensor
    valid: torch.Tensor
    normal: torch.Tensor
    rig: Rig
    panorama_size: tuple[int, int]

    def __len__(self) -> int:
        return int(self.distance.shape[0])

    @property
    def size(self) -> int:
        return int(self.distance.shape[-1])

    @property
    def device(self) -> torch.device:
        return self.distance.device

    def with_distance(self, distance: torch.Tensor) -> Views:
        return replace(self, distance=distance)


FRUSTUM_MARGIN = 0.25


def project_views(dirs: torch.Tensor, rig: Rig) -> tuple[torch.Tensor, torch.Tensor]:
    rotations, translations = rig.extrinsics[:, :3, :3], rig.extrinsics[:, :3, 3]
    cam = torch.einsum("nij,hwj->nhwi", rotations, dirs) + translations[:, None, None]
    depth = cam[..., 2]
    homogeneous = torch.einsum("nij,nhwj->nhwi", rig.intrinsics, cam)
    denominator = torch.where(depth != 0, homogeneous[..., 2], torch.ones_like(depth))
    uv = homogeneous[..., :2] / denominator[..., None]
    in_view = (depth > 0) & (uv > 0).all(-1) & (uv < 1).all(-1)
    return uv, in_view


def frustum_weight(uv: torch.Tensor, margin: float = FRUSTUM_MARGIN) -> torch.Tensor:
    edge = torch.minimum(torch.minimum(uv[..., 0], 1 - uv[..., 0]), torch.minimum(uv[..., 1], 1 - uv[..., 1]))
    return (edge / margin).clamp(0.0, 1.0)


def sample_crops(source: torch.Tensor, uv: torch.Tensor, mode: str) -> torch.Tensor:
    size = source.shape[-1]
    grid = ((uv.clamp(0, 1) * size - 0.5) / (size - 1)) * 2 - 1
    return F.grid_sample(source, grid, mode=mode, padding_mode="border", align_corners=True)


class ErpWarp:
    def __init__(self, views: Views, width: int, height: int, *, dirs: torch.Tensor | None = None) -> None:
        self.views = views
        self.width, self.height = width, height
        self.dirs = erp_directions(width, height, views.device) if dirs is None else dirs
        self.uv, self.in_view = project_views(self.dirs, views.rig)

    def log_distance(self, index: slice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        uv, in_view = self.uv[index], self.in_view[index]
        valid_source = self.views.valid[index, None].float()
        log_d = torch.log(self.views.distance[index].float().clamp_min(1e-12))
        coverage = sample_crops(valid_source, uv, "bilinear")[:, 0]
        warped = sample_crops(log_d[:, None] * valid_source, uv, "bilinear")[:, 0] / coverage.clamp_min(1e-3)
        valid = in_view & (coverage > 0.5)
        warped = torch.where(valid, warped, torch.zeros_like(warped))
        return warped, valid, torch.where(valid, frustum_weight(uv), torch.zeros_like(warped))

    def normals(self, index: slice) -> torch.Tensor:
        valid_source = self.views.valid[index, None].float()
        source = torch.nan_to_num(self.views.normal[index].float()).permute(0, 3, 1, 2) * valid_source
        coverage = sample_crops(valid_source, self.uv[index], "bilinear")
        return (sample_crops(source, self.uv[index], "bilinear") / coverage.clamp_min(1e-3)).permute(0, 2, 3, 1)


GRID = (512, 256)
HUBER = 0.05
RIDGE = 1e-3
GAUGE = 1e3
ITERATIONS = 6
MAX_PIXELS = 20_000


def align(x: Views) -> Views:
    warp = ErpWarp(x, *GRID)
    log_d, valid, weight = warp.log_distance(slice(None))
    log_scale = solve_log_scales(log_d, valid, weight, 0)
    return x.with_distance(x.distance * torch.exp(log_scale)[:, None, None].to(x.distance.dtype))


def solve_log_scales(log_d: torch.Tensor, valid: torch.Tensor, weight: torch.Tensor, seed: int) -> torch.Tensor:
    n = log_d.shape[0]
    device = log_d.device
    pixels = _covered_pixels(valid, seed)
    if pixels.numel() == 0: return torch.zeros(n, device=device)
    vi, vj, px = _pairs(valid.reshape(n, -1)[:, pixels], pixels)
    residual = log_d.reshape(n, -1)[vi, px] - log_d.reshape(n, -1)[vj, px]
    pair_weight = weight.reshape(n, -1)[vi, px] * weight.reshape(n, -1)[vj, px]
    m = vi.numel()
    design = torch.zeros(m, n, device=device)
    rows = torch.arange(m, device=device)
    design[rows, vi] = 1.0
    design[rows, vj] = -1.0
    eye = torch.eye(n, dtype=torch.float64, device=device)
    regulariser = (RIDGE * m / n) * eye + (GAUGE * m / n) * torch.ones_like(eye)
    weights = pair_weight.clone()
    theta = torch.zeros(n, dtype=torch.float64, device=device)
    for _ in range(ITERATIONS):
        check_abort()
        weighted = design * weights[:, None]
        theta = torch.linalg.solve((weighted.T @ design).double() + regulariser, (weighted.T @ (-residual)).double())
        r = residual + design @ theta.float()
        weights = pair_weight * torch.clamp(HUBER / r.abs().clamp_min(1e-9), max=1.0)
    return theta.float()


def _covered_pixels(valid: torch.Tensor, seed: int) -> torch.Tensor:
    cover = valid.sum(0).reshape(-1)
    pixels = torch.nonzero(cover >= 2).squeeze(1)
    if pixels.numel() <= MAX_PIXELS: return pixels
    generator = torch.Generator().manual_seed(seed)
    return pixels[torch.randperm(pixels.numel(), generator=generator)[:MAX_PIXELS].to(pixels.device)]


def _pairs(valid_at_pixels: torch.Tensor, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = valid_at_pixels.shape[0]
    vi_all, vj_all = torch.triu_indices(n, n, 1, device=pixels.device)
    pair_index, pixel_index = torch.nonzero(valid_at_pixels[vi_all] & valid_at_pixels[vj_all], as_tuple=True)
    return vi_all[pair_index], vj_all[pair_index], pixels[pixel_index]
