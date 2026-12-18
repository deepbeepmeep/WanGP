# VGGT-Omega points in the reference camera's frame, the scene cube, the per-voxel point packing of the Grog3D flows, the optional
# outdoor point filters and the gravity frame, inference port of facebookresearch/grog3d (grog3d/utils/{points,filters,fps}.py,
# grog3d/inference/gravity.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# WanGP changes: farthest point sampling in PyTorch (PyTorch3D's sample_farthest_points semantics: first point at index 0, the selected
# points never chosen again, the first of equal distances), crowded voxels sampled in batches of similar sizes; the random thinning of
# very crowded voxels uses a generator seeded by the generation's seed.
import dataclasses
import math

import numpy as np
import torch

CONF_THRESHOLD = 2.0  # only pixels above this raw VGGT confidence condition the model and bound the cube
PAD_FRAC = 0.02  # the cube's padding per side (the training rule)
FPS_POINTS = 1024  # crowded voxels: farthest-point candidates
MAX_POINTS_PER_VOXEL = 1024  # then the most confident
FPS_MAX_GROUP = 16384  # voxels above this are thinned at random first
FPS_ELEMENTS = 1 << 24  # padded points per farthest-point batch
SINUSOIDAL_POSITION_CHANNELS = 24
CULL_STATS_CONF_QUANTILE = 0.10
CULL_STATS_MAX_PIXELS = 5_000_000
FLOATER_GRID = 128
COS_10_DEG = 0.9848
VOTE_CANDIDATES = 2000
VOTE_CHUNK = 256


@dataclasses.dataclass
class Geometry:
    """VGGT-Omega's prediction on its (H, W) grid; world = the reference camera."""
    depth: torch.Tensor  # (V, H, W)
    confidence: torch.Tensor  # (V, H, W) raw, 1 + exp(x)
    extrinsics: torch.Tensor  # (V, 3, 4) world -> camera, OpenCV
    intrinsics: torch.Tensor  # (V, 3, 3) pixels
    camera_tokens: torch.Tensor  # (V, 2048) last-layer camera token of each view


@dataclasses.dataclass(frozen=True)
class Cube:
    """An axis-aligned cube [lo, lo + side)^3 in the scene frame."""
    lo: torch.Tensor  # (3,)
    side: torch.Tensor  # ()

    def contains(self, points):
        unit = (points - self.lo.to(points.dtype)) / self.side.to(points.dtype)
        return torch.isfinite(points).all(-1) & ((unit >= 0) & (unit < 1)).all(-1)


def unproject(depth, extrinsics, intrinsics):
    """(V, H, W) depth -> (V, H, W, 3) VGGT world points."""
    _, height, width = depth.shape
    ys, xs = torch.meshgrid(torch.arange(height, dtype=depth.dtype, device=depth.device), torch.arange(width, dtype=depth.dtype, device=depth.device), indexing="ij")
    x = (xs[None] - intrinsics[:, 0, 2, None, None]) * depth / intrinsics[:, 0, 0, None, None]
    y = (ys[None] - intrinsics[:, 1, 2, None, None]) * depth / intrinsics[:, 1, 1, None, None]
    camera = torch.stack((x, y, depth), dim=-1)
    rotation, translation = extrinsics[:, :3, :3], extrinsics[:, None, None, :3, 3]
    return torch.einsum("vhwj,vjk->vhwk", camera - translation, rotation)


def observations(geometry, conf_threshold=CONF_THRESHOLD, frame=None):
    """((V, H, W, 3) points, (V, H, W) confidence) in the reference camera's frame (float64), rotated by frame (rows = scene axes) if
    given, at the precision training cached them (FP16 depth and confidence); pixels at or below conf_threshold are NaN."""
    extrinsics, intrinsics = geometry.extrinsics.to(torch.float64), geometry.intrinsics.to(torch.float64)
    depth = geometry.depth.to(torch.float64).to(torch.float16).to(torch.float64)
    confidence = geometry.confidence.to(torch.float16).to(torch.float32)
    world = unproject(depth, extrinsics, intrinsics)
    points = torch.einsum("vhwj,kj->vhwk", world, extrinsics[0, :3, :3]) + extrinsics[0, :3, 3]
    if frame is not None:
        points = points @ frame.to(points).T
    if conf_threshold is None:
        return points, confidence
    keep = confidence > float(conf_threshold)
    return points.masked_fill(~keep[..., None], torch.nan), confidence


def fit_cube(points):
    """The cube over every finite point, padded by PAD_FRAC per side, and those points flattened to (N, 3) FP32."""
    flat = points.reshape(-1, 3)
    flat = flat[torch.isfinite(flat).all(-1)].float()
    lo, hi = flat.amin(dim=0), flat.amax(dim=0)
    side = (hi - lo).amax() * (1.0 + 2.0 * PAD_FRAC)
    return Cube(lo=(lo + hi) * 0.5 - side * 0.5, side=side), flat


def bounded_confidence(confidence):
    """Raw VGGT confidence mapped to [0, 1)."""
    logged = torch.log(confidence.clamp_min(1.0))
    return logged / (1.0 + logged)


def position_features(position, resolution):
    """[-1, 1] cube XYZ and a sinusoidal embedding of its voxel-index position, from one grid cycle up to Nyquist."""
    centered = position * (resolution / 2.0)
    base, extra = divmod(SINUSOIDAL_POSITION_CHANNELS // 2, 3)
    low = min(math.pi, 2.0 * math.pi / resolution)
    sines, cosines = [], []
    for axis in range(3):
        frequencies = torch.exp(torch.linspace(math.log(low), math.log(math.pi), base + int(axis < extra), dtype=centered.dtype, device=centered.device))
        phases = centered[..., axis:axis + 1] * frequencies
        sines.append(torch.sin(phases))
        cosines.append(torch.cos(phases))
    return torch.cat((position, *sines, *cosines), dim=-1)


def voxel_ids(points, cube, resolution):
    """(inside mask, voxel id) of every point on a resolution^3 lattice over cube; ids of points outside are meaningless."""
    unit = (points - cube.lo.to(points.dtype)) / cube.side.to(points.dtype)
    cell = torch.floor(unit * resolution).long()
    inside = torch.isfinite(points).all(-1) & ((cell >= 0) & (cell < resolution)).all(-1)
    return inside, (cell[:, 0] * resolution + cell[:, 1]) * resolution + cell[:, 2]


def confidence_order(ids, confidence, cells, keep):
    """(order, per-voxel counts): each voxel's `keep` most confident points, grouped by voxel, in one exact stable sort on
    id << 31 | (INT32_MAX - confidence bits)."""
    bits = confidence.to(torch.float32).clamp_min(0.0).contiguous().view(torch.int32)
    keys = (ids.to(torch.int64) << 31) | (0x7FFFFFFF - bits).to(torch.int64)
    order = torch.sort(keys, stable=True).indices
    counts = torch.bincount(ids, minlength=cells)
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.arange(order.numel(), device=ids.device) - starts[ids[order]]
    return order[rank < keep], counts.clamp(max=keep)


def farthest_points(points, lengths, count):
    """PyTorch3D sample_farthest_points(points, lengths, K=count, random_start_point=False) indices (N, count): every cloud starts at its
    index 0, the selected points are never chosen again, the first of equal distances wins; clouds hold at least count points."""
    batch, width, _ = points.shape
    rows = torch.arange(batch, device=points.device)
    valid = torch.arange(width, device=points.device)[None] < lengths[:, None]
    distances = torch.where(valid, torch.full((), float("inf"), device=points.device), torch.full((), -1.0, device=points.device))
    picked = torch.zeros(batch, count, dtype=torch.long, device=points.device)
    selected = picked[:, 0]
    for k in range(1, count):
        distances[rows, selected] = -1.0
        last = points[rows, selected]
        distances = torch.where(valid & (distances >= 0), torch.minimum(distances, ((points - last[:, None]) ** 2).sum(-1)), distances)
        selected = distances.argmax(dim=1)
        picked[:, k] = selected
    return picked


def _fps_candidates(points, voxel, crowded, generator):
    """Indices of FPS_POINTS farthest-point samples in each crowded voxel (voxels above FPS_MAX_GROUP points are first thinned at random)."""
    shuffle = torch.randperm(crowded.numel(), device=voxel.device, generator=generator)
    members = crowded[shuffle[torch.argsort(voxel[crowded[shuffle]], stable=True)]]
    _, counts = torch.unique_consecutive(voxel[members], return_counts=True)
    starts, lengths = torch.cumsum(counts, 0) - counts, counts.clamp(max=FPS_MAX_GROUP)
    points = points.float()
    order = torch.argsort(lengths, descending=True)  # batches of similar sizes: less padding, same samples
    chosen, first = [], 0
    while first < len(order):
        width = int(lengths[order[first]])
        last = min(len(order), first + max(1, FPS_ELEMENTS // width))
        group = order[first:last]
        slot = torch.arange(width, device=points.device)
        index = members[(starts[group][:, None] + slot[None]).clamp(max=members.numel() - 1)]
        valid = slot[None] < lengths[group][:, None]
        padded = torch.where(valid[..., None], points[index], torch.zeros_like(points[index]))
        picked = farthest_points(padded, lengths[group], FPS_POINTS)
        chosen.append(index.gather(1, picked).flatten())
        first = last
    return torch.cat(chosen)


def select(points, confidence, cube, resolution, generator):
    """Indices of the points a resolution^3 lattice over cube keeps: per voxel, farthest-point candidates when crowded, then the most
    confident."""
    inside, voxel = voxel_ids(points, cube, resolution)
    index = torch.nonzero(inside & torch.isfinite(confidence)).flatten()
    voxel = voxel[index]
    cells = resolution ** 3
    crowded = torch.bincount(voxel, minlength=cells)[voxel] > FPS_POINTS
    candidates = torch.nonzero(~crowded).flatten()
    dense = torch.nonzero(crowded).flatten()
    if dense.numel():
        candidates = torch.cat([candidates, _fps_candidates(points[index], voxel, dense, generator)])
    order, _ = confidence_order(voxel[candidates], confidence[index][candidates], cells, MAX_POINTS_PER_VOXEL)
    return index[candidates[order]]


def pack(points, confidence, rgb, cube, resolution, generator):
    """((P, 31) features, (R^3,) per-voxel counts): the selected points grouped by voxel, as the flows' point branch reads them."""
    keep = select(points, confidence, cube, resolution, generator)
    points, confidence, rgb = points[keep], confidence[keep], rgb[keep].float()
    finite = torch.isfinite(points).all(-1) & torch.isfinite(rgb).all(-1) & torch.isfinite(confidence)
    unit = (points - cube.lo.to(points.dtype)) / cube.side.to(points.dtype)
    inside, ids = voxel_ids(points, cube, resolution)
    inside &= finite
    ids = ids[inside]
    position = (2.0 * unit[inside] - 1.0).to(torch.float32)
    features = torch.cat([rgb[inside].clamp(0.0, 1.0), bounded_confidence(confidence[inside].float())[:, None], position_features(position, resolution)], dim=-1)
    return features[torch.argsort(ids, stable=True)], torch.bincount(ids, minlength=resolution ** 3)


# Opt-in filters for outdoor and unbounded scenes: the pixels they drop get a NaN depth, so the gravity frame, the scene cube and every
# point the flows see skip them; the radius cull runs first.
def _drop(geometry, drop):
    return dataclasses.replace(geometry, depth=geometry.depth.masked_fill(drop, float("nan")))


def _finite_observations(geometry):
    points, confidence = observations(geometry, conf_threshold=None)
    return points, confidence, torch.isfinite(points).all(-1) & torch.isfinite(confidence)


def radius_cull(geometry, radius):
    """Drop the pixels radius or more median distances from the median point of the pixels at or above the 10th confidence percentile."""
    points, confidence, finite = _finite_observations(geometry)
    floor = torch.quantile(confidence[finite].float()[:CULL_STATS_MAX_PIXELS], CULL_STATS_CONF_QUANTILE)
    stats = points[finite & (confidence >= floor)]
    centre = stats.median(dim=0).values
    scale = (stats - centre).norm(dim=-1).median().clamp(min=1e-6)
    outside = finite & ((points - centre).norm(dim=-1) / scale >= radius)
    return _drop(geometry, outside), int(outside.sum())


def drop_floaters(geometry, min_frac, conf_threshold=CONF_THRESHOLD, grid=FLOATER_GRID):
    """Drop the pixels of small disconnected pieces (26-connected components of a grid^3 occupancy over the confident pixels holding
    fewer than min_frac of them), and the less confident pixels outside the confident bound."""
    from scipy import ndimage

    points, confidence, finite = _finite_observations(geometry)
    confident = finite & (confidence >= conf_threshold)
    if not bool(confident.any()):
        raise ValueError(f"No VGGT-Omega pixel has a confidence of at least {conf_threshold}.")
    lo, hi = points[confident].amin(dim=0), points[confident].amax(dim=0)
    size = (hi - lo).amax().clamp(min=1e-6) / grid
    inside = finite & ((points >= lo) & (points <= hi)).all(-1)
    cells = torch.floor((torch.where(finite[..., None], points, lo) - lo) / size).long().clamp(0, grid - 1)
    occupied = np.zeros((grid,) * 3, dtype=bool)
    occupied[tuple(cells[confident].cpu().numpy().T)] = True
    labels, count = ndimage.label(occupied, structure=np.ones((3, 3, 3)))
    labels = torch.from_numpy(labels).to(cells.device)
    piece = labels[cells[..., 0], cells[..., 1], cells[..., 2]]
    sizes = torch.bincount(piece[confident], minlength=count + 1)
    small = sizes < min_frac * int(confident.sum())
    small[0] = False
    drop = finite & (~inside | small[piece])
    return _drop(geometry, drop), int(drop.sum())


def filter_points(geometry, cull_radius=None, floater_frac=None):
    """geometry after the requested filters (radius cull, then floater drop) and the number of pixels each dropped."""
    record = {}
    if cull_radius:
        geometry, record["cull_radius"] = radius_cull(geometry, cull_radius)
    if floater_frac:
        geometry, record["drop_floaters"] = drop_floaters(geometry, floater_frac)
    return geometry, record


# Gravity alignment: GenRecon's Manhattan "mean-up" frame of the points, the vertical axis chosen from the cameras.
def _unit(vector):
    return vector / vector.norm().clamp_min(1e-12)


def grid_normals(points, stride=2):
    """(N, 3) unit normals of (V, H, W, 3) NaN-masked grid points, from the cross product of the +-stride pixel differences."""
    s = stride
    dx = points[:, s:-s, 2 * s:] - points[:, s:-s, :-2 * s]
    dy = points[:, 2 * s:, s:-s] - points[:, :-2 * s, s:-s]
    normals = torch.linalg.cross(dx, dy).reshape(-1, 3)
    length = normals.norm(dim=-1)
    keep = torch.isfinite(normals).all(dim=-1) & (length > 0)
    return normals[keep] / length[keep, None]


def dominant_axis(normals, generator, perpendicular_to=None):
    """The strongest antipodally symmetric normal cluster, optionally among the directions perpendicular to an axis found."""
    candidates = normals
    if perpendicular_to is not None:
        projected = candidates - (candidates @ perpendicular_to)[:, None] * perpendicular_to[None]
        length = projected.norm(dim=-1)
        candidates = projected[length > 1e-6] / length[length > 1e-6, None]
        if not len(candidates):
            raise ValueError("No surface normal is off the first Manhattan axis.")
    sample = candidates[torch.randperm(len(candidates), generator=generator)[:VOTE_CANDIDATES].to(candidates.device)]
    votes = torch.cat([((sample[i:i + VOTE_CHUNK] @ normals.T).abs() > COS_10_DEG).sum(dim=1) for i in range(0, len(sample), VOTE_CHUNK)])
    axis = sample[int(votes.argmax())]
    member = (normals @ axis).abs() > COS_10_DEG
    if int(member.sum()) >= 3:
        cluster = normals[member]
        axis = _unit((cluster * torch.sign(cluster @ axis)[:, None]).sum(dim=0))
    return axis


def gravity_frame(down, x_hint):
    """Rows [x, down, z]: x is x_hint levelled onto the plane normal to down (z if x_hint is vertical), z = x cross down."""
    down = _unit(down.double())
    x_hint = x_hint.to(down)
    if abs(float(x_hint @ down)) > 0.99:
        x_hint = torch.tensor([0.0, 0.0, 1.0], dtype=down.dtype, device=down.device)
    x = _unit(x_hint - (x_hint @ down) * down)
    return torch.stack([x, down, torch.linalg.cross(x, down)])


def manhattan_scene_frame(points, camera_up, max_normals=100_000, seed=0):
    """Rows [x, down, z] (float64) in the points' frame: camera_up picks the vertical Manhattan axis and its sign, the reference camera's
    x the horizontal axis that becomes x."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    normals = grid_normals(points.float())
    if len(normals) < 3:
        raise ValueError(f"{len(normals)} surface normals are too few for a Manhattan frame.")
    if len(normals) > max_normals:
        normals = normals[torch.randperm(len(normals), generator=generator)[:max_normals].to(normals.device)]
    a1 = dominant_axis(normals, generator)
    a2 = dominant_axis(normals, generator, perpendicular_to=a1)
    a2 = _unit(a2 - (a2 @ a1) * a1)
    axes = torch.stack([a1, a2, torch.linalg.cross(a1, a2)]).double()
    dots = axes @ _unit(camera_up.to(axes))
    vertical = int(dots.abs().argmax())
    down = -axes[vertical] * torch.sign(dots[vertical])
    x_hint = torch.tensor([1.0, 0.0, 0.0], dtype=axes.dtype, device=axes.device)
    horizontal = axes[[i for i in range(3) if i != vertical]]
    reach = horizontal @ x_hint
    best = int(reach.abs().argmax())
    return gravity_frame(down, horizontal[best] * torch.sign(reach[best]))


def estimate_gravity_frame(geometry):
    """The scene frame (FP32 rows [x, down, z] in the reference camera's frame, p_scene = F @ p) of the confident points, with the summed
    up of every camera as the vertical hint."""
    rotation = geometry.extrinsics[:, :3, :3].double()
    down = (rotation[:, 1, :] @ rotation[0].T).mean(0)
    points, _ = observations(geometry)
    return manhattan_scene_frame(points.cpu(), -down.cpu()).to(geometry.extrinsics)
