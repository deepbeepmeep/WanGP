# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-objects, f91db41.
"""Weighted FlexiCubes for SAM's learned deformation, crossing weights, diagonal choices and RGB."""
# Adapted from FlexiCubes in SAM 3D Objects.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# See the License for the specific language governing permissions and limitations under the License.
import torch

from models.hi3d.flexicubes import FlexiCubes
from shared.utils.phase_progress import check_abort


def corners(device):
    i = torch.arange(8, device=device, dtype=torch.int32)
    return torch.stack([i >> bit & 1 for bit in range(3)], 1)


def code(x):
    return (x[..., 0] * 257 + x[..., 1]) * 257 + x[..., 2]


def decode(i):
    return torch.stack((i // 66049, i // 257 % 257, i % 257), dim=-1)


def lookup(keys, wanted):
    index = torch.searchsorted(keys, wanted).clamp_max_(len(keys) - 1)
    return torch.where(keys[index] == wanted, index, -1)


def grid(coords, features):
    """Average shared corner predictions. Only instantiate cells touching a negative corner, including empty neighbours."""
    steps = corners(coords.device)
    offsets = code(steps)
    keys = code(coords)
    indices = keys[:, None] + offsets
    verts, inverse, counts = torch.unique(indices.flatten(), return_inverse=True, return_counts=True)
    data = torch.zeros((len(verts), 7), device=coords.device, dtype=torch.float32)
    # Accumulate in chunks so the normal-map channels never need expanding.
    for start in range(0, len(features), 65536):
        f = features[start:start + 65536].float()
        values = torch.cat((f[:, :8, None], f[:, 8:32].reshape(-1, 8, 3), f[:, 53:].reshape(-1, 8, 6)[..., :3]), -1)
        data.index_add_(0, inverse[start * 8:(start + len(f)) * 8], values.flatten(0, 1))
        check_abort()
    del inverse, indices
    data.div_(counts[:, None])
    data[:, 0].sub_(1 / 256)
    inside = verts[data[:, 0] < 0]
    if not len(inside):
        raise ValueError("The mesh decoder found no surface. Try a tighter selection or more steps.")
    cells = torch.unique((inside[:, None] - offsets).flatten())
    origin = decode(cells)
    cells = cells[(origin >= 0).all(1) & (origin < 256).all(1)]
    wanted = cells[:, None] + offsets
    # Unpredicted grid vertices have SDF +1, zero displacement and zero colour logits.
    v, cube = torch.unique(wanted.flatten(), return_inverse=True)
    data = torch.cat((data, data.new_tensor([[1., 0, 0, 0, 0, 0, 0]])))[lookup(verts, v)]
    position = decode(v).float().div_(256).sub_(.5).add_(data[:, 1:4].tanh(), alpha=1 / 512)
    attributes = torch.cat((position, data[:, 4:].sigmoid()), 1)
    sorted_keys, order = keys.sort()
    sources = lookup(sorted_keys, cells)
    weights = features[order[sources], 32:53].float().masked_fill_(sources[:, None] < 0, 0)
    return decode(cells), cube.view(-1, 8), data[:, 0], attributes, weights


def extract(coords, features):
    origin, cube, sdf, attrs, weights = grid(coords, features)
    check_abort()
    fc = FlexiCubes(coords.device)
    surface, occupancy = fc._identify_surf_cubes(sdf, cube)
    cases = fc._get_case_id_sparse(occupancy, surface, 256, origin)
    edges, ids, counts, crossing = fc._identify_surf_edges(sdf, cube, surface)
    w = weights[surface]
    beta, alpha = (1 + .99 * w[:, :20].tanh()).split((12, 8), 1)
    gamma = .99 * w[:, 20].sigmoid() + .005
    # Each nonempty DMC table row produces one dual vertex from up to seven edge crossings.
    groups = fc.dmc_table[cases.long()]
    owner, slot = torch.where(groups[..., 0] >= 0)
    groups = groups[owner, slot]
    target, item = torch.where(groups >= 0)
    cell = owner[target]
    edge = groups[target, item].long()
    offset = cell * 12 + edge
    endpoints = edges[ids.flatten()[offset].long()].long()
    a = alpha[cell[:, None], fc.cube_edges.view(12, 2)[edge].long()]
    d = sdf[endpoints] * a
    t = (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
    vertex = torch.lerp(attrs[endpoints[:, 0]], attrs[endpoints[:, 1]], t)
    weight = beta[cell, edge, None]
    dual = attrs.new_zeros((len(owner), 6)).index_add_(0, target, vertex * weight)
    dual.div_(attrs.new_zeros((len(owner), 1)).index_add_(0, target, weight))
    check_abort()
    mapping = torch.zeros(ids.numel(), device=ids.device, dtype=torch.long).scatter_(0, offset, target)
    keep = (counts == 4) & crossing
    sorted_edges, sort = ids.flatten()[keep].sort(stable=True)
    quads = mapping[keep][sort].reshape(-1, 4)
    flip = sdf[edges[sorted_edges[::4].long(), 0].long()] > 0
    q = torch.where(flip[:, None], quads[:, [0, 1, 3, 2]], quads[:, [2, 3, 1, 0]])
    g = gamma[owner[q]]
    first = g[:, 0] * g[:, 2] > g[:, 1] * g[:, 3]
    faces = torch.where(first[:, None], q[:, [0, 1, 2, 0, 2, 3]], q[:, [0, 1, 3, 3, 1, 2]])
    if not faces.numel():
        raise ValueError("The mesh decoder found no complete faces for the selection.")
    return dual[:, :3].contiguous(), faces.reshape(-1, 3).int(), dual[:, 3:].contiguous()
