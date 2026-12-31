# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A mesh of the first panorama, to know how far its surfaces are from any camera."""

import numpy as np
import torch
import torch.nn.functional as F

from models.mundus.dev.render.erp import erp_directions
from models.mundus.dev.render.pinhole import project

PROXY_JUMP_RTOL = 0.1
PROXY_MAX_SIDE = 256
_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


class KeyframeProxy:
    """Meshes of panoramas, rendered to depth."""

    def __init__(self, device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device)
        self._meshes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add_panorama(self, name: str, distance: np.ndarray | torch.Tensor) -> None:
        """Add the surface of a distance map, without the triangles that would bridge a depth step."""
        if name in self._meshes:
            return
        r = torch.as_tensor(distance, dtype=torch.float32, device=self.device)
        h, w = r.shape
        vertices = (erp_directions(h, w, self.device) * r[..., None]).reshape(-1, 3).contiguous()
        index = torch.arange(h * w, device=self.device, dtype=torch.int32).view(h, w)
        right = torch.roll(index, -1, dims=1)
        v00, v01, v10, v11 = index[:-1], right[:-1], index[1:], right[1:]
        triangles = torch.cat(
            [
                torch.stack([v00, v01, v10], -1).reshape(-1, 3),
                torch.stack([v01, v11, v10], -1).reshape(-1, 3),
            ]
        )
        self._meshes[name] = (vertices, triangles[self._known(r, triangles)].contiguous())

    @staticmethod
    def _known(depth: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
        padded = F.pad(torch.cat([depth[:, -1:], depth, depth[:, :1]], 1)[None, None], (0, 0, 1, 1), mode="replicate")
        span = (F.max_pool2d(padded, 3, 1) + F.max_pool2d(-padded, 3, 1))[0, 0]
        edge = (span > PROXY_JUMP_RTOL * depth.clamp_min(1e-6)).reshape(-1)
        corner = depth.reshape(-1)[triangles.long()]
        return (corner.amin(1) > 0) & ~edge[triangles.long()].any(1)

    @torch.no_grad()
    def depth(self, c2w: np.ndarray, intrinsics: np.ndarray, height: int, width: int) -> np.ndarray:
        """Return the depth of the nearest surface seen from a camera; infinite where there is none."""
        w2c = torch.linalg.inv(torch.as_tensor(np.asarray(c2w, dtype=np.float64), device=self.device)).float()
        matrix = torch.as_tensor(np.asarray(intrinsics, dtype=np.float32), device=self.device)
        depth = torch.full((height * width,), float("inf"), dtype=torch.float32, device=self.device)
        for vertices, triangles in self._meshes.values():
            cam = vertices @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[:, 2]
            u, v = project(cam, matrix)
            zbuf = torch.full_like(depth, float("inf"))
            for start in range(0, len(triangles), 4_000_000):
                _rasterize(zbuf, triangles[start : start + 4_000_000].long(), z, u, v, height=height, width=width)
            hit = torch.isfinite(zbuf)
            depth[hit] = zbuf[hit]
        return depth.view(height, width).cpu().numpy()


def _rasterize(
    zbuf: torch.Tensor,
    tri: torch.Tensor,
    z: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    *,
    height: int,
    width: int,
) -> None:
    tz, tu, tv = z[tri], u[tri], v[tri]
    keep = (tz > 1e-3).all(1) & (tu.amax(1) >= 0) & (tu.amin(1) < width) & (tv.amax(1) >= 0) & (tv.amin(1) < height)
    tz, tu, tv = tz[keep], tu[keep], tv[keep]
    if len(tz) == 0:
        return
    edges = torch.stack([tu.roll(1, 1) - tu, tv.roll(1, 1) - tv], -1).norm(dim=-1).amax(1)
    need = (edges.ceil().long() + 1).clamp(1, PROXY_MAX_SIDE)
    inverse = 1.0 / tz
    low = 0
    for side in _BUCKETS:
        sel = (need > low) & (need <= side)
        low = side
        if not sel.any():
            continue
        bary = _barycentric(side, zbuf.device)
        pu = tu[sel] @ bary.T
        pv = tv[sel] @ bary.T
        pz = 1.0 / (inverse[sel] @ bary.T)
        px, py = pu.floor().long(), pv.floor().long()
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        zbuf.scatter_reduce_(0, (py[inside] * width + px[inside]), pz[inside], reduce="amin")


def _barycentric(side: int, device: torch.device) -> torch.Tensor:
    if side == 1:
        return torch.full((1, 3), 1.0 / 3.0, device=device)
    i, j = torch.meshgrid(torch.arange(side, device=device), torch.arange(side, device=device), indexing="ij")
    inside = (i + j) <= side - 1
    b1 = i[inside].float() / (side - 1)
    b2 = j[inside].float() / (side - 1)
    return torch.stack([1.0 - b1 - b2, b1, b2], -1)
