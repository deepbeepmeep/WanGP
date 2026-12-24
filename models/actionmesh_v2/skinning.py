# ActionMeshV2 mesh deformation, port of facebook/ActionMeshV2 (actionmeshv2/representations/mesh/{deformation,welding}.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# The reference mesh follows the generated nodes: 1024 joints on its surface (the nodes, then farthest point samples), moved as rigidly as
# possible (ARAP, Sorkine & Alexa 2007) with the nodes fixed, then linear blend skinning of the vertices by their nearest joints along the
# surface.
# Modified by DeepBeepMeep for WanGP: on WanGP meshes, without trimesh; coarse meshes are subdivided for the solve; parts that hold no node
# are attached to the nearest surface that has one (they stayed still); the searches keep the nearest joints only, not a table of all
# distances; the solve sums in a fixed order and accepts joints without neighbours.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from dataclasses import dataclass

import numpy as np
import torch

from shared.mesh3d import face_normals, remove_degenerate
from shared.utils.phase_progress import check_abort
from .nodes import extend_farthest_points

BOX_EXTENT = 0.95  # half side of the box of the reference, in the model frame
WELD_TOLERANCE = 1e-3  # vertices closer than this share of the mesh's largest extent are merged for the solve
WELD_EDGE_SHARE = 0.25  # but never farther than this share of its median edge: a dense mesh would collapse
MIN_SOLVE_VERTICES = 8192  # a coarser mesh is subdivided for the solve
JOINTS, VERTEX_JOINTS, GRAPH_NEIGHBORS = 1024, 6, 8
GLB_JOINTS = 4  # joints per vertex of a glTF skin that every viewer reads
SHARPNESS = 3.0  # concentration of the skinning weights
ARAP_ITERATIONS, PROXIMITY = 10, 0.03  # proximity: pull of the free joints towards their starting position
BRIDGE_GAP = 0.02  # a part without node is attached where it lies within this share of the mesh's size of the surface that has nodes


@dataclass
class Skinning:
    """An animation as linear blend skinning: a vertex x goes, at frame t, to sum_i w_i (R_i^t (x - g_i) + p_i^t) over its joints i."""
    joints: torch.Tensor     # (V, GLB_JOINTS) joints of each vertex
    weights: torch.Tensor    # (V, GLB_JOINTS), rows of sum 1
    rest: torch.Tensor       # (M, 3) joint positions at rest, g
    positions: torch.Tensor  # (T, M, 3) joint positions of every frame, p
    rotations: torch.Tensor  # (T, M, 3, 3) joint rotations from the rest pose, R

    def deform(self, vertices, frame):
        """The rest vertices (V, 3) at a frame."""
        offsets = vertices[:, None] - self.rest[self.joints]
        moved = torch.einsum("vkij,vkj->vki", self.rotations[frame][self.joints], offsets) + self.positions[frame][self.joints]
        return (self.weights[..., None] * moved).sum(1)


def _unique_edges(faces, count):
    """The edges (E, 2) of faces (F, 3), sorted, and the index (F, 3) of the edges (0, 1), (1, 2) and (2, 0) of each face."""
    pairs = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    keys, index = np.unique(pairs[:, 0] * count + pairs[:, 1], return_inverse=True)
    return np.stack([keys // count, keys % count], axis=1), index.reshape(-1, 3)


def _subdivide(vertices, faces):
    """Each face in four through the middles of its edges; the vertices keep their indices, the new ones follow."""
    edges, middle = _unique_edges(faces, len(vertices))
    (a, b, c), (ab, bc, ca) = faces.T, (middle + len(vertices)).T
    faces = np.concatenate([np.stack(corners, axis=1) for corners in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return np.concatenate([vertices, vertices[edges].mean(axis=1)]), faces


def _components(edges, count):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(coo_matrix((np.ones(len(edges), np.int8), edges.T), shape=(count, count)), directed=False)


class Reference:
    """The reference mesh: `mesh`, the asset without its degenerate faces, and the surface the model works on, in the model frame (Y-up,
    centered, its largest side filling the box): `vertices` (float64) and `faces` of the welded, finely enough divided mesh, `edges` along which
    distances are measured, `vertex_map`: the welded vertex of each vertex of `mesh`."""

    def __init__(self, mesh, weld_tolerance=WELD_TOLERANCE):
        from scipy.spatial import cKDTree

        self.mesh = remove_degenerate(mesh.to("cpu"))
        if len(self.mesh.faces) == 0:
            raise ValueError("The reference mesh has no surface.")
        vertices, faces = self.mesh.vertices.double().numpy(), self.mesh.faces.long().numpy()
        edges, _ = _unique_edges(faces, len(vertices))
        radius = min(weld_tolerance * float(np.ptp(vertices, axis=0).max()), WELD_EDGE_SHARE * float(np.median(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1))))
        # In 64 bits: a pair of vertices is numbered below by count * first + second, past 32 bits from 46341 vertices on
        self.vertex_map = _components(cKDTree(vertices).query_pairs(radius, output_type="ndarray"), len(vertices))[1].astype(np.int64)
        first = np.unique(self.vertex_map, return_index=True)[1]
        edges, faces = self.vertex_map[edges], self.vertex_map[faces]
        faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]
        if len(faces) == 0:
            raise ValueError("The reference mesh has no surface.")

        vertices = vertices[first]
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        self.center, self.scale = (low + high) / 2, BOX_EXTENT / ((high - low + 1e-6) / 2).max()
        vertices = (vertices - self.center) * self.scale
        while len(vertices) < MIN_SOLVE_VERTICES:
            vertices, faces = _subdivide(vertices, faces)
        # The edges of the faces that welding collapsed stay: they keep the surface connected
        edges = np.sort(np.concatenate([edges[edges[:, 0] != edges[:, 1]], _unique_edges(faces, len(vertices))[0]]), axis=1)
        keys = np.unique(edges[:, 0] * len(vertices) + edges[:, 1])
        self.vertices, self.faces, self.edges = vertices, faces, np.stack([keys // len(vertices), keys % len(vertices)], axis=1)

    def sample_surface(self, count, seed):
        """(count, 6) FP32: points drawn uniformly on the surface, with their face normals."""
        generator = np.random.default_rng(seed)
        corners = self.vertices[self.faces]
        normals = face_normals(torch.from_numpy(self.vertices), torch.from_numpy(self.faces)).numpy()
        areas = np.linalg.norm(normals, axis=1)
        total = np.cumsum(areas)
        picked = np.minimum(np.searchsorted(total, generator.random(count) * total[-1]), len(total) - 1)
        along = generator.random((count, 2))
        along = np.where(along.sum(axis=1, keepdims=True) > 1, 1 - along, along)  # the other half of the parallelogram, folded back
        corners = corners[picked]
        points = corners[:, 0] + (along[..., None] * (corners[:, 1:] - corners[:, :1])).sum(axis=1)
        return torch.from_numpy(np.concatenate([points, normals[picked] / np.maximum(areas[picked, None], 1e-30)], axis=1)).float()

    def skinning(self, node_vertices, positions, rotations):
        """The Skinning of `mesh`, in its own frame, that follows the nodes: node_vertices (K,): their vertices; positions (T, K, 3) and
        rotations (T, K, 3, 3) in the model frame, frame 0 being the reference."""
        joints, weights, rest, positions, rotations = solve_joints(self.vertices, self.edges, node_vertices, positions, rotations)
        # Only the largest weights, as a glTF skin holds them
        weights, order = weights[self.vertex_map].topk(min(GLB_JOINTS, weights.shape[1]), dim=1)
        joints = joints[self.vertex_map].gather(1, order)
        center = torch.from_numpy(self.center)
        to_asset = lambda points: (points.double() / self.scale + center).float()
        return Skinning(joints, (weights / weights.sum(dim=1, keepdim=True)).float(), to_asset(rest), to_asset(positions), rotations.float())


# ---------------------------------------------------------------------------- distances along the surface
def _attach_parts(vertices, edges, nodes):
    """The edges, with those that attach the parts of the mesh that hold no node to the nearest surface that does: from the closest vertex of
    each part, and from all its vertices that lie almost on that surface (clothes, eyes, buttons follow what is under them)."""
    from scipy.spatial import cKDTree

    count, parts = _components(edges, len(vertices))
    anchored = np.isin(parts, parts[nodes])
    loose, anchors = np.flatnonzero(~anchored), np.flatnonzero(anchored)
    if len(loose) == 0:
        return edges
    gaps, nearest = cKDTree(vertices[anchors]).query(vertices[loose])
    closest = np.full(count, np.inf)
    np.minimum.at(closest, parts[loose], gaps)
    kept = (gaps <= closest[parts[loose]]) | (gaps <= BRIDGE_GAP * np.linalg.norm(np.ptp(vertices, axis=0)))
    return np.concatenate([edges, np.stack([anchors[nearest[kept]], loose[kept]], axis=1)])


class _Geodesics:
    """Shortest paths along the edges from M joints, searched only as far as needed: `nearest` and `distances` (V, k), the k joints nearest to
    each vertex; `between` (M, M), the distances from each joint (row) to the joints within reach, infinite beyond."""

    def __init__(self, vertices, edges, joints, k):
        from scipy.sparse import coo_matrix

        count = len(vertices)
        lengths = np.maximum(np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1), 1e-12)
        self.graph = coo_matrix((lengths, edges.T), shape=(count, count)).tocsr()
        self.vertices, self.joints, self.size = vertices, joints, float(np.linalg.norm(np.ptp(vertices, axis=0)))
        self.parts_count, self.parts = _components(edges, count)
        self.nearest, self.distances = np.zeros((count, k), np.int64), np.full((count, k), np.inf)
        self.between = np.full((len(joints), len(joints)), np.inf)
        self.limits = np.full(len(joints), -1.0)  # how far each joint was searched

    def solve(self, queries):
        """Exact distances for queries (rows, n, k): the k nearest of the first n joints of each row, rows being "vertices" or "joints"."""
        queries = [(np.arange(len(self.vertices)) if rows == "vertices" else self.joints, rows == "joints", n, min(k, n)) for rows, n, k in queries]
        radius = np.zeros(len(self.joints))
        for rows, _, n, k in queries:
            radius[:n] = np.maximum(radius[:n], self._first_radius(rows, n, k))
        for limit in np.unique(radius):
            self._search(np.flatnonzero(radius == limit), limit)
        for query in queries:
            self._complete(*query)

    def _search(self, columns, limit):
        """Dijkstra from the joints `columns` up to limit."""
        from scipy.sparse.csgraph import dijkstra

        columns = columns[self.limits[columns] < limit]
        step = max(1, min(128, 2 ** 26 // len(self.vertices)))
        for start in range(0, len(columns), step):
            chunk = columns[start:start + step]
            found = dijkstra(self.graph, directed=False, indices=self.joints[chunk], limit=limit)
            self.between[chunk] = found[:, self.joints]
            # The vertices within the joint's previous limit already know it
            source, reached = np.nonzero((found > self.limits[chunk][:, None]) & np.isfinite(found))
            self._merge(reached, chunk[source], found[source, reached])
            check_abort()
        self.limits[columns] = limit

    def _merge(self, vertices, joints, distances):
        if len(vertices) == 0:
            return
        order, k = np.lexsort((joints, distances, vertices)), self.distances.shape[1]
        vertices, joints, distances = vertices[order], joints[order], distances[order]
        touched, starts, counts = np.unique(vertices, return_index=True, return_counts=True)
        rank, row = np.arange(len(vertices)) - np.repeat(starts, counts), np.repeat(np.arange(len(touched)), counts)
        kept = rank < k
        reach, index = np.full((len(touched), 2 * k), np.inf), np.zeros((len(touched), 2 * k), np.int64)
        reach[:, :k], index[:, :k] = self.distances[touched], self.nearest[touched]
        reach[row[kept], k + rank[kept]], index[row[kept], k + rank[kept]] = distances[kept], joints[kept]
        best = np.argsort(reach, axis=1, kind="stable")[:, :k]
        self.distances[touched], self.nearest[touched] = np.take_along_axis(reach, best, axis=1), np.take_along_axis(index, best, axis=1)

    def _first_radius(self, rows, n, k):
        """A little more than the straight distance from the rows to their k-th nearest of the first n joints, for 90 % of them."""
        from scipy.spatial import cKDTree

        sample = rows[np.linspace(0, len(rows) - 1, min(len(rows), 4096)).astype(np.int64)]
        reach = cKDTree(self.vertices[self.joints[:n]]).query(self.vertices[sample], k=k)[0].reshape(len(sample), -1)[:, -1]
        return max(1.25 * float(np.quantile(reach, 0.9)), 1e-3 * self.size)

    def _complete(self, rows, between, n, k):
        """Searches farther until each row knows its k nearest of the first n joints. A joint missing from a row is farther than its own limit
        and than the straight line: a row is complete once its k-th distance is below a radius up to which all joints near it were searched."""
        from scipy.spatial import cKDTree

        parts, index = self.parts[self.joints[:n]], np.arange(len(rows))
        few = np.bincount(parts, minlength=self.parts_count)[self.parts[rows]] < k  # their part of the mesh holds fewer joints: all of them
        self._search(np.flatnonzero(np.isin(parts, self.parts[rows[few]])), np.inf)
        index, radius = index[~few], self.limits[:n].min()
        while True:
            reach = np.partition(self.between[:n, index], k - 1, axis=0)[k - 1] if between else self.distances[index, k - 1]
            index = index[~(reach < radius)]
            if len(index) == 0:
                return
            radius = 1.5 * radius if 1.5 * radius < self.size else np.inf
            if np.isfinite(radius):
                near = cKDTree(self.vertices[rows[index]]).query(self.vertices[self.joints[:n]], distance_upper_bound=radius)[0] <= radius
            else:
                near = np.isin(parts, self.parts[rows[index]])
            self._search(np.flatnonzero(near), radius)


# ---------------------------------------------------------------------------- as rigid as possible
def _skinning_weights(distances):
    """Weights (N, k) of the k nearest joints from their distances, nearest first: Gaussian, its width a third of the farthest one; rows of
    sum 1 (0 for a joint out of reach)."""
    squares, reached = distances.square(), torch.isfinite(distances)
    width = (torch.where(reached, squares, 0).amax(dim=1, keepdim=True) / SHARPNESS ** 2).clamp(min=1e-8)
    weights = torch.where(reached, torch.exp(-(squares - squares[:, :1]) / (2 * width)), 0)
    return weights / weights.sum(dim=1, keepdim=True)


def _nearest_rotation(matrices):
    """Closest proper rotations to matrices (..., 3, 3)."""
    u, _, vh = torch.linalg.svd(matrices)
    return torch.cat([u[..., :2], u[..., 2:] * torch.linalg.det(u @ vh)[..., None, None]], dim=-1) @ vh


def solve_joints(vertices, edges, nodes, node_positions, node_rotations):
    """The joints of the surface: the K nodes (vertices of indices nodes) first, then farthest point samples. Returns, on the CPU, the joints
    (V, k) of each vertex and their weights, and of the joints the rest positions (M, 3), the positions (T, M, 3) and rotations (T, M, 3, 3) of
    every frame. The solve runs in FP64 on the device of node_positions (T, K, 3) and node_rotations (T, K, 3, 3)."""
    device, count, frames = node_positions.device, len(nodes), len(node_positions)
    surface = torch.from_numpy(vertices)
    joints = extend_farthest_points(surface.float().to(device), torch.as_tensor(nodes, device=device), JOINTS).cpu().numpy()
    geodesics = _Geodesics(vertices, _attach_parts(vertices, edges, joints[:count]), joints, VERTEX_JOINTS)
    geodesics.solve([("vertices", len(joints), VERTEX_JOINTS), ("joints", len(joints), GRAPH_NEIGHBORS + 1), ("joints", count, VERTEX_JOINTS)])
    vertex_weights = _skinning_weights(torch.from_numpy(geodesics.distances))
    between = torch.from_numpy(geodesics.between).to(device)

    # Start: the joints skinned by the nodes, which are on their own transforms
    rest, targets = surface[joints].to(device), node_positions.double()
    turns = (node_rotations @ node_rotations[:1].transpose(-1, -2)).double()
    shifts = targets - torch.einsum("tkij,kj->tki", turns, targets[0])
    reach, nearest = between[:count].T.topk(min(VERTEX_JOINTS, count), dim=1, largest=False)
    weights = _skinning_weights(reach)
    start = torch.einsum("mk,tmkij,mj->tmi", weights, turns[:, nearest], rest) + torch.einsum("mk,tmki->tmi", weights, shifts[:, nearest])
    start[:, :count] = targets

    # Graph: each joint with its nearest ones; an edge pulls with the inverse of its squared length
    between = torch.minimum(between, between.T).fill_diagonal_(float("inf"))
    reach, neighbors = between.topk(min(GRAPH_NEIGHBORS, len(joints) - 1), dim=1, largest=False)
    offsets = rest[neighbors] - rest[:, None]
    stiffness = torch.where(torch.isfinite(reach), 1 / offsets.square().sum(-1).clamp(min=1e-12), 0)
    index = torch.arange(neighbors.numel(), device=device)
    incidence = torch.zeros((len(joints), neighbors.numel()), dtype=torch.float64, device=device)  # +1 at the end of an edge, -1 at its start
    incidence[neighbors.flatten(), index] = 1
    incidence[index // neighbors.shape[1], index] = -1
    laplacian = (incidence * stiffness.flatten()) @ incidence.T
    pull = (PROXIMITY * laplacian.diagonal().mean()).clamp(min=1e-9)

    def best_rotations(positions):
        posed = positions[:, neighbors] - positions[:, :, None]
        return _nearest_rotation(torch.einsum("mk,tmki,mkj->tmij", stiffness, posed, offsets))

    positions = start.clone()
    if len(joints) > count:
        factor = torch.linalg.cholesky(laplacian[count:, count:] + pull * torch.eye(len(joints) - count, dtype=torch.float64, device=device))
        constant = pull * start[:, count:] - torch.einsum("fk,tki->tfi", laplacian[count:, :count], targets)
        for _ in range(ARAP_ITERATIONS):
            turned = torch.einsum("mk,tmij,mkj->tmki", stiffness, best_rotations(positions), offsets)
            sums = (incidence[count:] @ turned.permute(1, 2, 0, 3).reshape(neighbors.numel(), -1)).view(-1, frames, 3).transpose(0, 1)
            solved = torch.cholesky_solve((sums + constant).transpose(0, 1).reshape(len(joints) - count, -1), factor)
            positions[:, count:] = solved.view(-1, frames, 3).transpose(0, 1)
            check_abort()
    return torch.from_numpy(geodesics.nearest), vertex_weights, rest.float().cpu(), positions.float().cpu(), best_rotations(positions).float().cpu()
