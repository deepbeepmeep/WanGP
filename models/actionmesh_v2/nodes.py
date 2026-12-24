# ActionMeshV2 deformation nodes and window sampler, port of facebook/ActionMeshV2 (actionmeshv2/nodes.py, models/flow.py and pipeline.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# The pose of an asset is 128 nodes on its surface, each with a position and a rotation from the reference pose, packed as 9 channels (the
# position, then the first two rows of the rotation).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import math

import torch
import torch.nn.functional as F


def pack_nodes(positions, rotations):
    """Positions (..., 3) and rotations (..., 3, 3) to packed nodes (..., 9)."""
    return torch.cat([positions, rotations[..., :2, :].flatten(-2).to(positions)], dim=-1)


def unpack_nodes(packed):
    """Packed nodes (..., 9) to positions (..., 3) and rotations (..., 3, 3), made orthonormal by Gram-Schmidt."""
    first = F.normalize(packed[..., 3:6], dim=-1)
    second = packed[..., 6:9]
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return packed[..., :3], torch.stack([first, second, torch.linalg.cross(first, second)], dim=-2)


def farthest_points(points, count):
    """Indices (count,) of the farthest point samples of points (N, 3), from the first one."""
    index = torch.zeros(count, dtype=torch.int64, device=points.device)
    distances = torch.full((len(points),), float("inf"), device=points.device)
    for i in range(1, count):
        distances = torch.minimum(distances, (points - points[index[i - 1]]).square().sum(-1))
        index[i] = distances.argmax()
    return index


def extend_farthest_points(points, index, count):
    """The samples index (K,) of points (N, 3) followed by the farthest ones from them, count in all, fewer once every position is taken."""
    distances = torch.full((len(points),), float("inf"), device=points.device)
    for i in index:
        distances = torch.minimum(distances, (points - points[i]).square().sum(-1))
    picks, gaps = [], []
    for _ in range(count - len(index)):
        picks.append(distances.argmax())
        gaps.append(distances[picks[-1]])
        distances = torch.minimum(distances, (points - points[picks[-1]]).square().sum(-1))
    return torch.cat([index, torch.stack(picks)[torch.stack(gaps) > 0]]) if picks else index


def select_nodes(points, count, max_candidates, seed):
    """Indices (count,) of the reference nodes among points (N, 3): farthest point samples of at most max_candidates points drawn with seed."""
    candidates = torch.arange(len(points), device=points.device)
    if len(points) > max_candidates:
        drawn = torch.randperm(len(points), generator=torch.Generator(device="cpu").manual_seed(seed), device="cpu")[:max_candidates]
        candidates = drawn.to(points.device)
    return candidates[farthest_points(points[candidates], count)]


def smooth_positions(positions, smoothing):
    """Node positions (T, K, 3) smoothed over time by a Gaussian of sigma sqrt(2 * smoothing) frames (0: unchanged), the reference frame 0 kept."""
    frames = len(positions)
    if smoothing <= 0 or frames < 2:
        return positions
    sigma = math.sqrt(2.0 * smoothing)
    radius = min(math.ceil(3.0 * sigma), frames - 1)
    offsets = torch.arange(-radius, radius + 1, device=positions.device, dtype=torch.float32)
    kernel = torch.exp(-offsets.square() / (2.0 * sigma * sigma))
    signals = F.pad(positions.float().flatten(1).T[:, None], (radius, radius), mode="replicate")
    smoothed = F.conv1d(signals, (kernel / kernel.sum()).view(1, 1, -1))[:, 0].T.reshape(positions.shape).to(positions.dtype)
    smoothed[0] = positions[0]
    return smoothed


def windows(frames, size):
    """(start, stop) of the windows of size frames covering frames, each starting on the last frame of the previous one; the last window
    ends on the last frame, starting earlier when needed."""
    spans, start = [], 0
    while True:
        stop = min(start + size, frames)
        spans.append((max(0, stop - size), stop))
        if stop == frames:
            return spans
        start = stop - 1


def flow_schedule(steps, shift):
    """The flow steps (steps + 1,) FP32, from 1 (noise) down to 0, shifted towards the noise."""
    steps = torch.arange(1, steps + 1, dtype=torch.float64, device="cpu") / steps
    steps = shift * steps / (1 + (shift - 1) * steps)
    return torch.cat([(steps.float() * 1000).flip(0) / 1000, torch.zeros(1, device="cpu")])


def sample_window(velocity, noise, values, given, steps, shift, on_step):
    """The nodes (frames, K, 9) of one window: Euler steps of the rectified flow from noise. The first `given` frames are already known
    (values): frame 0 enters without noise and is never updated, the others are denoised, then set back to their value at the current
    noise level after each step. velocity(x, flow_step (frames,) in [0, 1000]) is the guided model; on_step(i) follows each step."""
    schedule = flow_schedule(steps, shift)
    x = noise.clone()
    x[0] = values[0]
    active = torch.ones(len(noise), device=noise.device)
    active[0] = 0
    for i in range(steps):
        change = velocity(x, active * float(schedule[i] * 1000))
        x[1:] += (schedule[i] - schedule[i + 1]).item() * change[1:]
        level = schedule[i + 1].item()
        x[1:given] = (1 - level) * values[1:given] + level * noise[1:given]
        on_step(i)
    return x
