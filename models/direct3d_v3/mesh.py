# Direct3D-V3 mesh stages, port of DreamTechAI/Direct3D-V3 (direct3d/utils/voxelization.py, direct3d/utils/sparse_mc.py,
# direct3d/utils/fill_holes.py, third_party/voxelization and third_party/fill_holes: MIT License, Copyright (c) 2026 Direct3D-V3
# contributors; see LICENSE in this folder): the patch tokens a mesh touches, the sparse marching cubes of the predicted SDF and the
# hole filling of its boundary loops.
# Modified by DeepBeepMeep for WanGP: the CUDA voxelization replaced by the shared batched separating-axis test of models.hi3d.voxelize
# (voxel cubes in grid units, a sparse result instead of a dense grid of the stage's resolution), the token budget's scale searched from
# an area estimate (the same 1 % steps), the CUDA hole filling in NumPy (same loops and scores; a clipped ear only updates its two
# neighbours' scores).
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import base64
import math
from itertools import product

import numpy as np
import torch
from tqdm import tqdm

from models.hi3d.voxelize import surface_voxels

EXTENT = 1.9  # upstream mesh_patches: the longest side of the mesh spans 1.9 of the [-1, 1] cube, halved by the voxelization
HOLE_EDGE = 0.30  # upstream sparse_mc_infer: hole loops whose edges and ear diagonals are at most this long (unit cube) are filled


class Frame:
    """Upstream mesh_patches normalization of a mesh: normalized = (v - center) * factor, the voxel grid spanning [-0.5, 0.5]."""

    def __init__(self, vertices, scale):
        low, high = vertices.amin(dim=0), vertices.amax(dim=0)
        self.extent = (high - low).max()
        self.center, self.scale = (low + high) / 2, scale

    def normalize(self, vertices):
        """Upstream's operations: centered, times 1.9 / extent, times the scale, halved."""
        return (vertices - self.center) * (EXTENT / self.extent) * self.scale * 0.5

    def denormalize(self, vertices):
        return vertices / ((EXTENT / self.extent) * self.scale * 0.5) + self.center


def _patches(normalized, faces, resolution, patch_size):
    """Upstream voxelize: the voxels of a resolution^3 grid (voxel i spans [i / (resolution - 1) - 0.5, (i + 1) / (resolution - 1) - 0.5])
    that a triangle overlaps, each with its next voxel along every axis, pooled into patches. Returns their coordinates (tokens, 3)
    int32 sorted as the dense grid's nonzero."""
    voxels = surface_voxels((normalized + 0.5) * (resolution - 1), faces, resolution).long()
    grid = resolution // patch_size
    low, high = voxels // patch_size, (voxels + 1).clamp_max_(resolution - 1) // patch_size
    del voxels
    keys = None
    for x, y, z in product((low, high), repeat=3):
        found = torch.unique((x[:, 0] * grid + y[:, 1]) * grid + z[:, 2])
        keys = found if keys is None else torch.unique(torch.cat((keys, found)))
    del low, high
    return torch.stack((keys // (grid * grid), keys // grid % grid, keys % grid), dim=1).int()


def mesh_patches(vertices, faces, resolution, patch_size, max_tokens):
    """Upstream mesh_patches: the patches of the centred mesh at the largest scale 0.99^k whose tokens fit max_tokens. The count follows
    the area (scale^2): the search starts near the estimate and walks to the first fitting k. Returns (coords (tokens, 3) int32, Frame)."""
    vertices = vertices.float()
    frame = Frame(vertices, 1.0)
    if float(frame.extent) <= 0:
        raise ValueError("The input mesh has zero extent.")
    counts = {}

    def patches(k):
        scale = 1.0
        for _ in range(k):
            scale *= 0.99
        if scale < 1 / (resolution - 1):
            raise ValueError(f"At resolution {resolution} the mesh needs more than {max_tokens} tokens.")
        frame.scale = scale
        coords = _patches(frame.normalize(vertices), faces, resolution, patch_size)
        if coords.shape[0] == 0:
            raise ValueError(f"No occupied patches at resolution {resolution}.")
        counts[k] = coords.shape[0]
        return coords

    coords = patches(0)
    if coords.shape[0] <= max_tokens:
        return coords, frame
    k = max(1, math.ceil(math.log(max_tokens / coords.shape[0]) / (2 * math.log(0.99))) - 2)
    coords = patches(k)
    if coords.shape[0] <= max_tokens:
        while k > 1 and counts.get(k - 1, max_tokens) <= max_tokens:
            fewer = patches(k - 1)
            if fewer.shape[0] > max_tokens:
                break
            k, coords = k - 1, fewer
    else:
        while coords.shape[0] > max_tokens:
            k += 1
            coords = patches(k)
    frame.scale = 1.0
    for _ in range(k):
        frame.scale *= 0.99
    tqdm.write(f"[Direct3D-V3] {resolution}^3: {counts[0]} patch tokens exceed {max_tokens}, mesh scaled by {frame.scale:.3f} ({coords.shape[0]} tokens)")
    return coords, frame


_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_tables = {}


def _case_table(device):
    if device not in _tables:
        from skimage.measure._marching_cubes_lewiner_luts import CASESCLASSIC
        shape, encoded = CASESCLASSIC
        table = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape).copy()
        _tables[device] = (torch.from_numpy(table).to(device), torch.tensor(_EDGES, device=device))
    return _tables[device]


def _surface_cells(keys, sdf, resolution):
    """Cells whose eight samples all exist and whose signs differ, as their corners' rows (classic marching cubes corner order) and case."""
    r = resolution
    offsets = keys.new_tensor([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r])
    bits = 2 ** torch.arange(8, device=keys.device)
    cells, cases = [], []
    for origins in keys.split(131072):
        neighbors = origins[:, None] + offsets
        index = torch.searchsorted(keys, neighbors).clamp_max_(len(keys) - 1)
        case = ((sdf[index] < 0).long() * bits).sum(1)
        active = (case != 0) & (case != 255) & (keys[index] == neighbors).all(1)
        cells.append(index[active])
        cases.append(case[active])
    return torch.cat(cells), torch.cat(cases)


def _cell_mesh(sdf, keys, cubes, case_ids, resolution):
    if not len(cubes):
        raise ValueError("No surface crosses the marching cubes threshold: check that the Object Image and the Input Mesh show the same object.")
    table, edges = _case_table(keys.device)
    rows = table[case_ids]
    owners, slots = (rows >= 0).nonzero(as_tuple=True)
    ends = cubes[owners[:, None], edges[rows[owners, slots].long()]]
    del rows, owners, slots
    n = len(keys)
    unique, faces = torch.unique(ends.amin(1) * n + ends.amax(1), return_inverse=True)  # one vertex per shared cell edge
    del ends
    a, b = unique // n, unique % n

    def positions(indices):
        k = keys[indices]
        return torch.stack((k // resolution ** 2, k // resolution % resolution, k % resolution), 1).float()

    t = sdf[a] / (sdf[a] - sdf[b])
    vertices = torch.lerp(positions(a), positions(b), t[:, None])
    return vertices / (resolution - 1) - 0.5, faces.reshape(-1, 3)


def sparse_marching_cubes(sdf, coords, resolution, patch_size, threshold):
    """Upstream sparse_mc_infer: sdf (tokens, patch_size^3) FP32 of the patches at coords (tokens, 3), the threshold level set of the
    resolution^3 grid as (vertices (V, 3) FP32 in [-0.5, 0.5], faces (F, 3) int64), its holes filled."""
    device = sdf.device
    origins = coords.long() * patch_size
    i = torch.arange(patch_size ** 3, device=device)
    offsets = (i // patch_size ** 2, i // patch_size % patch_size, i % patch_size)
    base = sum(origins[:, axis] * stride for axis, stride in enumerate((resolution ** 2, resolution, 1)))
    keys = base[:, None] + sum(offset * stride for offset, stride in zip(offsets, (resolution ** 2, resolution, 1)))
    valid = torch.ones_like(keys, dtype=torch.bool)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < resolution - 1)
    del base, coord
    keys, order = keys[valid].sort()
    if not len(keys):
        raise ValueError("No SDF samples fall inside the voxel grid.")
    values = sdf.reshape_as(valid)[valid][order] - threshold
    del valid, order
    cubes, case_ids = _surface_cells(keys, values, resolution)
    vertices, faces = _cell_mesh(values, keys, cubes, case_ids, resolution)
    del cubes, case_ids, values, keys
    return vertices, fill_holes(vertices, faces, HOLE_EDGE)


def _group_edges(faces, num_vertices):
    """Directed edges of the faces (side by side), their undirected keys, the keys' counts and each key's first edge."""
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.amin(1).long() * num_vertices + edges.amax(1)
    unique, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    first = torch.full_like(unique, len(edges))
    first.scatter_reduce_(0, inverse, torch.arange(len(edges), device=faces.device), reduce="amin")
    return edges, unique, counts, first


def fill_holes(vertices, faces, max_edge_length):
    """Upstream fill_holes_torch: faces with two boundary edges and faces on non-manifold edges dropped, then every closed boundary loop
    whose edges fit max_edge_length triangulated by ear clipping (the loops whose clipping cannot finish are left open)."""
    if not faces.numel():
        return faces
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = torch.unique(face_ids, return_counts=True)
    keep = torch.ones(len(faces), device=faces.device, dtype=torch.bool)
    keep[ids[number == 2]] = False
    keep[first[counts > 2] % len(faces)] = False  # edges are concatenated side by side: the owning face is the index modulo the faces
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)
    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, counts = torch.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[counts[inverse] < 3]][:, [1, 0]]
    if not len(boundary_edges):
        return faces
    loops = _boundary_loops(boundary_edges.cpu().numpy())
    if not loops:
        return faces
    filled = _ear_clipping(vertices.float().cpu().numpy(), loops, unique.cpu().numpy(), num_vertices, max_edge_length)
    if not len(filled):
        return faces
    return torch.cat((faces, torch.from_numpy(filled).to(device=faces.device, dtype=faces.dtype)))


def _boundary_loops(boundary_edges):
    """Upstream build_boundary_loops1 (fillhole.cpp): directed boundary edges (B, 2) chained into closed loops of at least 3 vertices,
    starting from the vertices in increasing order; at a vertex with several outgoing edges the walk alternates between its first two."""
    edge_map, edge_stat = {}, {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = edge_stat[v1] = 0
    visited, loops = set(), []
    for start in sorted(edge_map):
        if start in visited:
            continue
        loop, members, curr, prev, next_v = [start], {start}, start, -1, -1
        visited.add(start)
        while True:
            neighbors = edge_map.get(curr)
            if not neighbors:
                break
            next_v = neighbors[0] if len(neighbors) == 1 or prev == -1 else neighbors[edge_stat[curr] % 2]
            if next_v in members:
                break
            loop.append(next_v)
            members.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] += 1
                visited.add(v)
            loops.append(loop)
    return loops


def _ear_scores(points, ring, at, normal, edge_keys, num_vertices, limit_sq):
    """Upstream ear score (compute_angle_score_device1) of the corners at positions `at` of the ring: the interior angle (reflex angles
    past pi by the loop normal), plus 10 where the diagonal is already a mesh edge, inf where the diagonal exceeds the length limit."""
    count = len(ring)
    prev, curr, nxt = ring[(at - 1) % count], ring[at], ring[(at + 1) % count]
    p0, p1, p2 = points[prev], points[curr], points[nxt]
    v1, v2 = p1 - p0, p2 - p1
    len1 = np.sqrt((v1 * v1).sum(-1, dtype=np.float32)) + np.float32(1e-8)
    len2 = np.sqrt((v2 * v2).sum(-1, dtype=np.float32)) + np.float32(1e-8)
    cosine = np.clip(-(v1 * v2).sum(-1, dtype=np.float32) / (len1 * len2), np.float32(-1), np.float32(1))
    theta = np.arccos(cosine.astype(np.float64)).astype(np.float32)
    orient = (np.cross(v1, v2) * normal).sum(-1, dtype=np.float32)
    theta = np.where(orient < 0, (2.0 * math.pi - theta.astype(np.float64)).astype(np.float32), theta)
    keys = np.minimum(prev, nxt).astype(np.int64) * num_vertices + np.maximum(prev, nxt)
    found = np.searchsorted(edge_keys, keys)
    exists = (found < len(edge_keys)) & (edge_keys[np.minimum(found, len(edge_keys) - 1)] == keys)
    theta = np.where(exists, theta + np.float32(10.0), theta)
    if limit_sq is not None:
        diagonal = points[prev].astype(np.float64) - points[nxt]
        theta = np.where((diagonal * diagonal).sum(-1) <= limit_sq, theta, np.inf)
    return theta.astype(np.float64)


def _ear_clipping(points, loops, edge_keys, num_vertices, max_edge_length):
    """Upstream ear_clipping_batch_kernel: each loop triangulated by clipping its lowest-scoring ear first (the first one on ties); a
    loop with an edge longer than max_edge_length, or with no ear left within it, gives no triangle."""
    limit_sq = None if max_edge_length is None else float(max_edge_length) ** 2
    triangles = []
    for loop in loops:
        ring = np.asarray(loop, dtype=np.int64)
        if limit_sq is not None:
            sides = points[ring].astype(np.float64) - points[np.roll(ring, -1)]
            if ((sides * sides).sum(-1) > limit_sq).any():
                continue
        corners = points[ring]
        products = np.cross(corners, np.roll(corners, -1, axis=0))
        normal = np.cumsum(products, axis=0, dtype=np.float32)[-1]
        normal = normal / (np.sqrt((normal * normal).sum(dtype=np.float32)) + np.float32(1e-12))
        scores = _ear_scores(points, ring, np.arange(len(ring)), normal, edge_keys, num_vertices, limit_sq)
        clipped = []
        while len(ring) > 2:
            best = int(np.argmin(scores))
            if not np.isfinite(scores[best]):
                clipped = None
                break
            count = len(ring)
            clipped.append((ring[(best - 1) % count], ring[best], ring[(best + 1) % count]))
            ring, scores = np.delete(ring, best), np.delete(scores, best)
            if len(ring) > 2:
                at = np.unique(np.array([(best - 1) % len(ring), best % len(ring)]))
                scores[at] = _ear_scores(points, ring, at, normal, edge_keys, num_vertices, limit_sq)
        if clipped:
            triangles.extend(clipped)
    return np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
