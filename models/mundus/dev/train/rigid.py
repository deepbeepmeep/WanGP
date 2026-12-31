# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Rotations and projections in double precision, the same on the card and on the processor."""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

BLOCK = 1024


def rotate_rows(vectors: torch.Tensor, matrix: np.ndarray) -> torch.Tensor:
    """Multiply vectors by a matrix."""
    rows = vectors.reshape(-1, 3).to(torch.float64).contiguous()
    weights = np.ascontiguousarray(matrix, dtype=np.float64)
    if not rows.is_cuda:
        return torch.from_numpy(rows.numpy() @ weights.T).reshape(vectors.shape)
    out = torch.empty_like(rows)
    _rotate_kernel.run(
        rows,
        torch.from_numpy(weights.reshape(-1)).to(rows.device),
        out,
        len(rows),
        block=BLOCK,
        grid=(triton.cdiv(len(rows), BLOCK),),
        warmup=False,
        enable_fp_fusion=False,
    )
    return out.reshape(vectors.shape)


def unproject_pixels(
    z_depth: torch.Tensor,
    mask: torch.Tensor,
    intrinsics: np.ndarray,
    c2w: np.ndarray,
) -> torch.Tensor:
    """Return the points of the scene that the marked pixels of a depth map show."""
    intrinsics, c2w = np.asarray(intrinsics, dtype=np.float64), np.asarray(c2w, dtype=np.float64)
    pixel = torch.nonzero(mask.reshape(-1))[:, 0]
    z = z_depth.reshape(-1)[pixel].contiguous()
    width = z_depth.shape[-1]
    if not z_depth.is_cuda:
        rows, cols = np.divmod(pixel.numpy(), width)
        depth = z.numpy().astype(np.float64)
        x = (cols + 0.5 - intrinsics[0, 2]) * depth / intrinsics[0, 0]
        y = (rows + 0.5 - intrinsics[1, 2]) * depth / intrinsics[1, 1]
        points = np.stack((x, y, depth), axis=-1) @ c2w[:3, :3].T + c2w[:3, 3]
        return torch.from_numpy(points.astype(np.float32))
    out = torch.empty((len(pixel), 3), dtype=torch.float32, device=z_depth.device)
    if len(pixel) == 0:
        return out
    pose = torch.from_numpy(np.concatenate([c2w[:3, :3].reshape(-1), c2w[:3, 3]])).to(z_depth.device)
    matrix = torch.from_numpy(intrinsics.reshape(-1)).to(z_depth.device)
    _unproject_kernel.run(
        (z, pixel),
        (matrix, pose),
        out,
        (len(pixel), width),
        block=BLOCK,
        grid=(triton.cdiv(len(pixel), BLOCK),),
        warmup=False,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _dot3(x0: tl.tensor, x1: tl.tensor, x2: tl.tensor, m_ptr: tl.tensor, row: tl.constexpr) -> tl.tensor:
    total = tl.fma(x0, tl.load(m_ptr + 3 * row), tl.zeros_like(x0))
    total = tl.fma(x1, tl.load(m_ptr + 3 * row + 1), total)
    return tl.fma(x2, tl.load(m_ptr + 3 * row + 2), total)


@triton.jit
def _rotate_kernel(
    x_ptr: tl.tensor,
    m_ptr: tl.tensor,
    out_ptr: tl.tensor,
    total: tl.tensor,
    block: tl.constexpr,
) -> None:
    row = tl.program_id(0) * block + tl.arange(0, block)
    mask = row < total
    x0 = tl.load(x_ptr + 3 * row, mask=mask, other=0.0)
    x1 = tl.load(x_ptr + 3 * row + 1, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + 3 * row + 2, mask=mask, other=0.0)
    tl.store(out_ptr + 3 * row, _dot3(x0, x1, x2, m_ptr, 0), mask=mask)
    tl.store(out_ptr + 3 * row + 1, _dot3(x0, x1, x2, m_ptr, 1), mask=mask)
    tl.store(out_ptr + 3 * row + 2, _dot3(x0, x1, x2, m_ptr, 2), mask=mask)


@triton.jit
def _unproject_kernel(
    samples: tl.tuple,
    camera: tl.tuple,
    out_ptr: tl.tensor,
    shape: tl.tuple,
    block: tl.constexpr,
) -> None:
    z_ptr, pixel_ptr = samples
    k_ptr, pose_ptr = camera
    total, width = shape
    e = tl.program_id(0) * block + tl.arange(0, block)
    mask = e < total
    pixel = tl.load(pixel_ptr + e, mask=mask, other=0)
    z = tl.load(z_ptr + e, mask=mask, other=1.0).to(tl.float64)
    u = (pixel % width).to(tl.float64) + 0.5
    v = (pixel // width).to(tl.float64) + 0.5
    x = (u - tl.load(k_ptr + 2)) * z / tl.load(k_ptr)
    y = (v - tl.load(k_ptr + 5)) * z / tl.load(k_ptr + 4)
    px = _dot3(x, y, z, pose_ptr, 0) + tl.load(pose_ptr + 9)
    py = _dot3(x, y, z, pose_ptr, 1) + tl.load(pose_ptr + 10)
    pz = _dot3(x, y, z, pose_ptr, 2) + tl.load(pose_ptr + 11)
    tl.store(out_ptr + 3 * e, px.to(tl.float32), mask=mask)
    tl.store(out_ptr + 3 * e + 1, py.to(tl.float32), mask=mask)
    tl.store(out_ptr + 3 * e + 2, pz.to(tl.float32), mask=mask)
