# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Project a native FLiTo material field onto a different reconstruction of the same object."""
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree

from shared.utils.phase_progress import check_abort


def _sample_surface(mesh, count=8192):
    """Fixed area-weighted samples, independent of vertex density and of the generation RNG."""
    vertices = mesh.vertices.numpy()
    faces = mesh.faces.numpy()
    area = np.empty(len(faces), dtype=np.float64)
    for start in range(0, len(faces), 1 << 17):
        part = slice(start, start + (1 << 17))
        a, b, c = vertices[faces[part]].transpose(1, 0, 2)
        area[part] = np.linalg.norm(np.cross(b - a, c - a), axis=-1)
        check_abort()
    cumulative = area.cumsum()
    if not len(area) or not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
        raise ValueError("FLiTo Texture needs a non-empty triangle mesh.")
    rng = np.random.default_rng(0)
    chosen = cumulative.searchsorted(rng.random(count) * cumulative[-1], side="right")
    weights = rng.dirichlet(np.ones(3), size=count)
    return np.einsum("ni,nij->nj", weights, vertices[faces[chosen]])


def _rotation(matrix):
    left, _, right = np.linalg.svd(matrix)
    left[:, -1] *= np.linalg.det(left @ right)
    return left @ right


def align(source, target):
    """Similarity fit from mesh to field. Start with matching axes and with the nearest principal frame,
    then refine with trimmed iterative closest points. Never reflect or deform the supplied geometry."""
    x0, y0 = source.mean(0), target.mean(0)
    x, y = source - x0, target - y0
    scale = np.sqrt((y * y).sum(1).mean() / (x * x).sum(1).mean())
    a, b = [np.linalg.eigh(points.T @ points)[1] for points in (x, y)]
    candidates = (a @ np.diag(signs) @ b.T for signs in product((-1, 1), repeat=3))
    principal = max((r for r in candidates if np.linalg.det(r) > 0), key=np.trace)
    tree = cKDTree(target)
    best = None
    for rotation in (np.eye(3), principal):
        matrix = scale * rotation
        bias = y0 - x0 @ matrix
        last = np.inf
        for _ in range(30):
            check_abort()
            dist, idx = tree.query(source @ matrix + bias)
            cutoff = np.quantile(dist, 0.9)
            score = np.minimum(dist, cutoff).mean()
            if best is None or score < best[0]:
                best = score, matrix, bias
            if score >= last - 1e-6:
                break
            last = score
            keep = dist <= cutoff
            p, q = source[keep], target[idx[keep]]
            u, v = p.mean(0), q.mean(0)
            p, q = p - u, q - v
            rotation = _rotation(p.T @ q)
            matrix = rotation * np.clip(((p @ rotation) * q).sum() / (p * p).sum(), 0.8 * scale, 1.2 * scale)
            bias = v - u @ matrix
    return best[1:]


class Projection:
    """Nearest material samples for texels of the external mesh, including surfaces outside the thin voxel band."""
    def __init__(self, mesh, coords, grid_size):
        points = (coords.cpu().numpy().astype(np.float64) + 0.5) / grid_size - 0.5
        if not len(points):
            raise ValueError("FLiTo found no material voxels. Try a different image or seed.")
        x, y, z = _sample_surface(mesh).T
        matrix, bias = align(np.stack((x, -z, y), axis=1), points[::max(1, len(points) // 32768)])
        self.matrix, self.bias = matrix, bias
        self.tree = cKDTree(points)

    def __call__(self, voxels, attrs, positions, grid_size):
        result = attrs.new_empty((len(positions), attrs.shape[1]))
        for start in range(0, len(positions), 1 << 17):
            check_abort()
            part = slice(start, start + (1 << 17))
            x, y, z = positions[part].cpu().numpy().T
            query = np.stack((x, -z, y), axis=1) @ self.matrix + self.bias
            _, indices = self.tree.query(query, workers=8)
            result[part] = attrs[torch.from_numpy(indices).to(attrs.device)]
        return result, torch.ones(len(result), dtype=torch.bool, device=attrs.device)
