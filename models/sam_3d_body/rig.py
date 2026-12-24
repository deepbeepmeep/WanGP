# Copyright (c) Meta Platforms, Inc. and affiliates. Apache-2.0 (see LICENSE_MHR).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Momentum Human Rig LOD 1, adapted from facebookresearch/MHR v1.2.2, mhr/_torch_rig.py and _model.py.
The first 468 vertices are exactly the support of the keypoint regressor. Preserve the FBX vertex order on export.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _product(a, b):
    x, y, z, w = a.unbind(-1)
    i, j, k, r = b.unbind(-1)
    return torch.stack((w*i + x*r + y*k - z*j, w*j - x*k + y*r + z*i, w*k + x*j - y*i + z*r, w*r - x*i - y*j - z*k), -1)


def _rotate(q, v):
    axis = q[..., :3].expand_as(v)
    uv = torch.linalg.cross(axis, v)
    return v + 2 * (q[..., 3:] * uv + torch.linalg.cross(axis, uv))


def _compose(a, b):
    q = F.normalize(a[..., 3:7], dim=-1)
    scale = a[..., 7:]
    t = a[..., :3] + scale * _rotate(q, b[..., :3].expand_as(a[..., :3]))
    return torch.cat((t, _product(q, F.normalize(b[..., 3:7], dim=-1)), scale * b[..., 7:]), -1)


def _rotation(euler):
    half = euler * 0.5
    x, y, z = half.sin().unbind(-1)
    a, b, c = half.cos().unbind(-1)
    return torch.stack((x*b*c - a*y*z, a*y*c + x*b*z, a*b*z - x*y*c, a*b*c + x*y*z), -1)


def matrices(q):
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))


def _features(angles):
    x, y, z = angles.sin().unbind(-1)
    a, b, c = angles.cos().unbind(-1)
    return torch.stack((b*c - 1, b*z, -y, -a*z + x*y*c, a*c + x*y*z - 1, x*b), -1).flatten(1)


class Rig(nn.Module):
    def __init__(self):
        super().__init__()
        for key, shape in {
            'parameter_transform': (889, 204), 'joint_offsets': (127, 3), 'joint_prerotations': (127, 4), 'inverse_bind_pose': (127, 8),
            'activation': (3000, 750), 'correctives': (61833, 24, 3), 'base_shape': (18439, 3), 'shape_vectors': (45, 18439, 3),
            'skin_weights': (18439, 4), 'keypoint_mapping': (70, 595), 'joint_rotation': (127, 3, 3),
            'scale_mean': (68,), 'scale_comps': (28, 68), 'hand_pose_mean': (54,), 'right_wrist_coords': (3,),
            'root_coords': (3,), 'local_to_world_wrist': (3, 3)
        }.items():
            self.register_buffer(key, torch.empty(shape, dtype=torch.float32))
        for key, shape in {
            'fk_indices': (2, 266), 'skin_indices': (18439, 4), 'restore': (18439,), 'faces': (36874, 3),
            'vertex': (61833,), 'group': (61833,), 'hands': (54,), 'nonhand_param_idxs': (145,),
            'body_order': (130,), 'finger_order': (27,), 'finger_input': (54,)
        }.items():
            self.register_buffer(key, torch.empty(shape, dtype=torch.int64))

    def skeleton(self, params):
        jp = F.linear(params, self.parameter_transform).view(-1, 127, 7)
        angles = jp[..., 3:6]
        local = torch.cat((jp[..., :3] + self.joint_offsets, _product(self.joint_prerotations, _rotation(angles)), torch.exp2(jp[..., 6:])), -1)
        world = local.double()
        for indices in self.fk_indices.split((65, 56, 62, 83), 1):
            child, parent = indices.unbind()
            world.index_copy_(1, child, _compose(world.index_select(1, parent), world.index_select(1, child)))
        return world.float(), angles

    def forward(self, shape, params, final=False):
        state, angles = self.skeleton(params)
        count, rows = (18439, 61833) if final else (468, 2163)
        offsets = F.relu(F.linear(_features(angles[:, 2:]), self.activation)).view(-1, 125, 24)
        # Each active joint contributes one 24 x 3 block. No dense 633 MiB projection, even for the final surface.
        values = offsets.index_select(1, self.group[:rows]).transpose(0, 1)
        delta = torch.bmm(values, self.correctives[:rows]).transpose(0, 1)
        rest = torch.einsum("bi,ivd->bvd", shape, self.shape_vectors[:, :count]) + self.base_shape[:count]
        # Multiple joints contribute to the same position. Accumulate before rounding to keep the iterative pose feedback stable.
        rest = rest.double().index_add_(1, self.vertex[:rows], delta.double()).float()
        skin = _compose(state, self.inverse_bind_pose)
        joints = skin.index_select(1, self.skin_indices[:count].reshape(-1)).view(-1, count, 4, 8)
        points = joints[..., :3] + _rotate(F.normalize(joints[..., 3:7], dim=-1), joints[..., 7:] * rest[:, :, None])
        vertices = (points * self.skin_weights[:count, :, None]).sum(2) / 100
        skeleton = state[..., :3] / 100
        landmarks = self.keypoint_mapping @ torch.cat((vertices[:, :468], skeleton), 1)
        return landmarks, matrices(state[..., 3:7]), skeleton, vertices.index_select(1, self.restore) if final else None
