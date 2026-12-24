# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-body, b5c765a.
"""Decode the continuous rotation representation and merge wrist-constrained hand estimates."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .crop import MIN_HAND_SIZE
from .rig import matrices, _rotation


def _xyz(m):
    sy = torch.linalg.vector_norm(m[..., :2, 0], dim=-1)
    singular = sy < 1e-6
    x = torch.where(singular, torch.atan2(-m[..., 1, 2], m[..., 1, 1]), torch.atan2(m[..., 2, 1], m[..., 2, 2]))
    z = torch.where(singular, 0., torch.atan2(m[..., 1, 0], m[..., 0, 0]))
    return torch.stack((x, torch.atan2(-m[..., 2, 0], sy), z), -1)


def _continuous(values, triples, singles):
    x, y = values[..., :6 * triples].unflatten(-1, (triples, 6)).chunk(2, -1)
    x = F.normalize(x, dim=-1)
    z = F.normalize(torch.linalg.cross(x, y), dim=-1)
    angles = _xyz(torch.stack((x, torch.linalg.cross(z, x), z), -1)).flatten(-2)
    end = 6 * triples + 2 * singles
    s, c = values[..., 6 * triples:end].unflatten(-1, (singles, 2)).unbind(-1)
    return torch.cat((angles, torch.atan2(s, c), values[..., end:]), -1)


@dataclass
class Pose:
    root: torch.Tensor
    body: torch.Tensor
    shape: torch.Tensor
    scale: torch.Tensor
    hand: torch.Tensor

    def parameters(self, rig, hand_only=False):
        fingers = self.hand.reshape(-1, 2, 54) + rig.hand_pose_mean
        angles = _continuous(fingers.index_select(-1, rig.finger_input), 5, 12).index_select(-1, rig.finger_order)
        params = torch.cat((self.root, self.body, rig.scale_mean + self.scale @ rig.scale_comps), 1)
        params.index_copy_(1, rig.hands, angles.flatten(1))
        if hand_only:
            params.index_fill_(1, rig.nonhand_param_idxs, 0.)
        return params


def regress(rig, raw, hand):
    global6, cont, shape, scale, fingers, _ = raw.split((6, 260, 45, 28, 108, 72), -1)
    x, y = global6.chunk(2, -1)
    x = F.normalize(x, dim=-1)
    y = F.normalize(y - (x * y).sum(-1, keepdim=True) * x, dim=-1)
    angles = _xyz(torch.stack((x, y, torch.linalg.cross(x, y)), -1)).flip(-1)
    translation = torch.zeros_like(angles)
    if hand:
        rotation = matrices(_rotation(angles)) @ rig.local_to_world_wrist
        angles = _xyz(rotation)
        translation = -10 * (rotation @ (rig.right_wrist_coords - rig.root_coords) + rig.root_coords)
    body = _continuous(cont, 23, 58).index_select(1, rig.body_order)
    body[:, 62:116] = 0
    return Pose(torch.cat((translation, angles), -1), body, shape, scale, fingers)


def project(rig, pose, crop, cam, hand=False, final=False):
    pose.params = pose.parameters(rig, hand)
    points, pose.rotations, pose.joints, pose.vertices = rig(pose.shape, pose.params, final)
    if hand:
        points[:, :21] = 0
        points[:, 42:] = 0
    pose.points = points * points.new_tensor((1., -1., -1.))
    pose.camera = cam
    denom = -crop.size * cam[:, :1] * (10 if hand else 1) + 1e-8
    move = 2 * (crop.center - crop.origin) / denom
    pose.translation = torch.cat((move[:, :1] + cam[:, 1:2], move[:, 1:] - cam[:, 2:], 2 * crop.focal / denom), -1)
    xyz = pose.points + pose.translation[:, None]
    pose.depth = xyz[..., 2]
    pose.pixels = xyz[..., :2] * crop.focal / xyz[..., 2:] + crop.origin
    pose.crop_points = crop.normalize(pose.pixels)


def _wrist_matrix(angles):
    a, b, c = angles.cos().unbind(-1)
    x, z, y = angles.sin().unbind(-1)
    return torch.stack((b*c, -z, b*y, a*z*c+x*y, a*b, a*z*y-x*c, x*z*c-a*y, x*b, x*z*y+a*c), -1).unflatten(-1, (3, 3))


def _wrist_angles(m):
    # Choose the equivalent XZY solution closest to the rig's anatomical joint limits.
    v = torch.stack((torch.atan2(m[..., 2, 1], m[..., 1, 1]), (-m[..., 0, 1]).clamp(-1, 1).asin(),
                     torch.atan2(m[..., 0, 2], m[..., 0, 0])), -1)
    alt = (v + math.pi) * v.new_tensor((1., -1., 1.))
    alt = torch.atan2(alt.sin(), alt.cos())
    lo, hi = v.new_tensor((-2.2, -2.2, -1.2)), v.new_tensor((1., 1.5, 1.5))
    def error(value):
        return (value - value.clamp(lo, hi)).square().sum(-1, keepdim=True)
    return torch.where(error(alt) < error(v), alt, v)


def refine(rig, body, crop, hands, hand_crop, update):
    """Both hand crops share one batch. The left crop was mirrored before the right-hand decoder."""
    slots = [41, 43, 42, 31, 33, 32]
    original = _wrist_matrix(body.body[:, slots].reshape(2, 3))
    wrist = hands.rotations[:, 42].clone()
    wrist[0, 1:] *= -1

    def local(rotation):
        zero = rotation[0, [76, 40]] @ rig.joint_rotation[[77, 41]]
        return zero.mT @ wrist

    def consistent(rot):
        return (rot * original).sum((1, 2)) > 1 + 2 * math.cos(1.4)

    wrists = hands.pixels[:, 41].clone()
    wrists[0, 0] = crop.width - wrists[0, 0] - 1
    sizes = hand_crop.size[:, 0]
    valid = consistent(local(body.rotations)) & (sizes > MIN_HAND_SIZE) & (hands.crop_points.abs().amax((1, 2)) < .5)
    # The released single-person estimator uses the opposite crop width for the wrist-distance test.
    valid &= (wrists - body.pixels[0, [62, 41]]).norm(dim=1) < .25 * sizes.flip(0)
    coords = crop.normalize(torch.cat((wrists.flip(0), body.pixels[0, [8, 7]]))[None])
    keep = (coords[0].abs() < .5).all(-1) & valid[[1, 0, 1, 0]]
    ids = keep.nonzero().flatten()
    if not ids.numel():
        if not valid.any():
            return body
    else:
        labels = ids.new_tensor([41, 62, 8, 7]).index_select(0, ids)
        body = update(body.previous, (coords.index_select(1, ids) + .5, labels))

    fingers = hands.hand[:, 54:]
    scales = hands.scale[:, 8].clone()
    scales[0] = ((scales[0] * rig.scale_comps[8, 8] + rig.scale_mean[8]) - rig.scale_mean[9]) / rig.scale_comps[9, 9]
    candidate = body.scale.clone()
    candidate[0, [9, 8]] = scales
    candidate[:, 18:] = hands.scale[:, 18:].mean(0)
    merged = Pose(body.root, body.body, body.shape, candidate, fingers.reshape(1, 108))
    state, _ = rig.skeleton(merged.parameters(rig))
    rot = local(matrices(state[..., 3:7]))
    valid &= consistent(rot)
    body.body[:, slots] = torch.where(valid[:, None], _wrist_angles(rot), body.body[:, slots].reshape(2, 3)).flatten()
    body.hand = torch.where(valid[:, None], fingers, body.hand.reshape(2, 54)).reshape(1, 108)
    body.scale[0, [9, 8]] = torch.where(valid, scales, body.scale[0, [9, 8]])
    for out, new, start in ((body.scale, hands.scale, 18), (body.shape, hands.shape, 40)):
        count = valid.sum()
        average = (new[:, start:] * valid[:, None]).sum(0) / count.clamp(min=1)
        out[:, start:] = torch.where(count > 0, average, out[:, start:])
    return body
