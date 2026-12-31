# Adapted from Sperid Labs Corp., https://github.com/speridlabs/orb/tree/7202a2c46f8e310ea5c1b1ae79d804e1f7904028 (see LICENSE_Orb.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Multi-resolution spherical distance and normal fusion."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mmgp import runtime
from shared.utils.phase_progress import check_abort
from .solver import LeastSquares, lsmr
from .views import Rig, Views, erp_directions, pixel_centers, ErpWarp

VIEW_BYTES_PER_PIXEL = 4 * 4 * 12
MIN_VIEW_CHUNK = 2


@dataclass(slots=True)
class Observations:
    gx: torch.Tensor
    gy: torch.Tensor
    laplacian: torch.Tensor
    fidelity: torch.Tensor
    gx_weight: torch.Tensor
    gy_weight: torch.Tensor
    laplacian_weight: torch.Tensor
    fidelity_weight: torch.Tensor
    normal: torch.Tensor
    valid: torch.Tensor
    dirs: torch.Tensor


def accumulate(views: Views, width: int, height: int, with_normals: bool) -> Observations:
    z = lambda *shape: torch.zeros(shape, device=views.device)  # noqa: E731
    acc = Observations(
        gx=z(height, width), gy=z(height - 1, width), laplacian=z(height, width), fidelity=z(height, width),
        gx_weight=z(height, width), gy_weight=z(height - 1, width), laplacian_weight=z(height, width),
        fidelity_weight=z(height, width), normal=z(height, width, 3),
        valid=torch.zeros(height, width, dtype=torch.bool, device=views.device),
        dirs=erp_directions(width, height, views.device),
    )
    normal_weight = z(height, width)
    chunk = views_that_fit(len(views), width, height, views.device)
    for start in range(0, len(views), chunk):
        check_abort()
        index = slice(start, start + chunk)
        rig = Rig(views.rig.extrinsics[index], views.rig.intrinsics[index], views.rig.fov_deg)
        band = Views(views.distance[index], views.valid[index], views.normal[index], rig, views.panorama_size)
        warp = ErpWarp(band, width, height, dirs=acc.dirs)
        log_d, valid, weight = warp.log_distance(slice(None))
        acc.valid |= valid.any(0)
        _accumulate_derivatives(acc, log_d, weight)
        if with_normals:
            acc.normal += (warp.normals(slice(None)) * weight[..., None]).sum(0)
            normal_weight += weight.sum(0)
        del warp, log_d, valid, weight
    acc.gx = acc.gx / acc.gx_weight.clamp_min(1e-3)
    acc.gy = acc.gy / acc.gy_weight.clamp_min(1e-3)
    acc.laplacian = acc.laplacian / acc.laplacian_weight.clamp_min(1e-3)
    acc.fidelity = acc.fidelity / acc.fidelity_weight.clamp_min(1e-6)
    mean_normal = acc.normal / normal_weight.clamp_min(1e-3)[..., None]
    unit_normal = mean_normal / (mean_normal.norm(dim=-1, keepdim=True) + 1e-8)
    acc.normal = torch.where((normal_weight > 0)[..., None], unit_normal, torch.zeros_like(mean_normal))
    return acc


def views_that_fit(count: int, width: int, height: int, device: torch.device) -> int:
    if device.type != "cuda": return count
    # Keep the working set bounded even on an otherwise empty high-memory card.
    budget = min(runtime.free_vram() // 2, 1536 << 20)
    return max(MIN_VIEW_CHUNK, min(count, budget // (width * height * VIEW_BYTES_PER_PIXEL)))


def _accumulate_derivatives(acc: Observations, log_d: torch.Tensor, weight: torch.Tensor) -> None:
    wx = torch.minimum(weight, weight.roll(-1, dims=2))
    wy = torch.minimum(weight[:, :-1], weight[:, 1:])
    acc.gx += ((log_d - log_d.roll(-1, dims=2)) * wx).sum(0)
    acc.gx_weight += wx.sum(0)
    acc.gy += ((log_d[:, :-1] - log_d[:, 1:]) * wy).sum(0)
    acc.gy_weight += wy.sum(0)
    del wx, wy
    up = torch.cat([log_d[:, :1], log_d[:, :-1]], 1)
    down = torch.cat([log_d[:, 1:], log_d[:, -1:]], 1)
    laplacian = up + down + log_d.roll(1, dims=2) + log_d.roll(-1, dims=2) - 4 * log_d
    del up, down
    w_up = torch.cat([weight[:, :1], weight[:, :-1]], 1)
    w_down = torch.cat([weight[:, 1:], weight[:, -1:]], 1)
    lw = torch.minimum(torch.minimum(weight, w_up), torch.minimum(w_down, weight.roll(1, dims=2)))
    del w_up, w_down
    lw = torch.minimum(lw, weight.roll(-1, dims=2))
    acc.laplacian += (laplacian * lw).sum(0)
    acc.laplacian_weight += lw.sum(0)
    acc.fidelity += (log_d * weight).sum(0)
    acc.fidelity_weight += weight.sum(0)


MIN_COS = 0.15
VERTICAL_COS = 0.25
EDGE_TAU = 0.03
NORMAL_WEIGHT = 10.0


def snap_vertical(normal: torch.Tensor) -> torch.Tensor:
    snapped = normal.clone()
    snapped[..., 2] = 0.0
    snapped = snapped / (snapped.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.where((normal[..., 2].abs() <= VERTICAL_COS)[..., None], snapped, normal)


def vertical_rows(normal: torch.Tensor, obs: Observations) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = normal.shape[:2]
    drv = _ray_derivative_v(width, height, normal.device)
    n_dot_ray = (normal * obs.dirs).sum(-1)
    valid = (n_dot_ray.abs() > MIN_COS) & torch.isfinite(n_dot_ray) & (normal.norm(dim=-1) > 0.5)
    safe = torch.where(valid, n_dot_ray, torch.ones_like(n_dot_ray))
    px_dy = (normal * drv).sum(-1) / safe / height
    confidence = torch.where(valid, n_dot_ray.abs(), torch.zeros_like(n_dot_ray))
    grad_y = (px_dy[:-1] + px_dy[1:]) / 2
    horizontal = normal[..., 2].abs() > VERTICAL_COS
    edge_y = (obs.gy.abs() > EDGE_TAU) | (obs.gy_weight <= 0) | horizontal[:-1] | horizontal[1:]
    weight_y = torch.where(edge_y, torch.zeros_like(grad_y), torch.minimum(confidence[:-1], confidence[1:]))
    return grad_y, weight_y * NORMAL_WEIGHT


def _ray_derivative_v(width: int, height: int, device: torch.device) -> torch.Tensor:
    uv = pixel_centers(width, height, device)
    theta = (1.0 - uv[..., 0]) * 2 * math.pi
    phi = uv[..., 1] * math.pi
    cos_phi = torch.cos(phi)
    return math.pi * torch.stack([cos_phi * torch.cos(theta), cos_phi * torch.sin(theta), -torch.sin(phi)], -1)


FIDELITY_WEIGHT = 0.1
LSMR_TOLERANCE = 1e-5
COARSEST_WIDTH = 256


def fuse(views: Views, width: int, height: int, with_normals=True):
    initial = None
    if width > COARSEST_WIDTH:
        coarse, _ = fuse(views, width // 2, height // 2, False)
        initial = F.interpolate(coarse[None, None], size=(height, width), mode="bilinear").flatten()
    obs = accumulate(views, width, height, with_normals)
    system = _system(obs, with_normals)
    valid = obs.valid
    del obs
    solution, _ = lsmr(system.matvec, system.rmatvec, system.rhs, initial, height * width, atol=LSMR_TOLERANCE, btol=LSMR_TOLERANCE)
    return solution.reshape(height, width), valid


def _system(obs: Observations, with_normals: bool) -> LeastSquares:
    def pad(values):
        return F.pad(values, (0, 0, 0, 1))

    weights = [(obs.gx_weight > 0).float(), pad((obs.gy_weight > 0).float()),
               (obs.laplacian_weight > 0).float(), FIDELITY_WEIGHT * (obs.fidelity_weight > 0).float()]
    targets = [obs.gx, pad(obs.gy), obs.laplacian, obs.fidelity]
    if with_normals:
        target, weight = vertical_rows(snap_vertical(obs.normal), obs)
        weights.append(pad(weight))
        targets.append(pad(target))
    return LeastSquares(weights, targets)
