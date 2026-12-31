# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Judging a heading: is there floor under it, and room for a body above it?"""

from dataclasses import dataclass

import numpy as np

from models.mundus.dev.nav.erp_maps import sample_erp

Surface = tuple[np.ndarray, np.ndarray, float]


@dataclass(frozen=True, slots=True)
class OrientationConfig:
    """Limits of a walkable heading, in heights of the camera above the floor."""

    path_start_floor_heights: float = 0.35
    path_end_floor_heights: float = 3.0
    path_samples: int = 28
    footprint_samples: int = 5
    body_radius_floor_heights: float = 0.16
    support_radius_tolerance: float = 0.16
    support_height_tolerance: float = 0.18
    support_alignment_min: float = 0.72
    support_fraction_min: float = 0.86
    step_support_min: float = 0.8
    front_support_min: float = 0.6
    front_quadrant_deg: float = 45.0
    tube_radius_floor_heights: float = 0.14
    tube_levels_floor_heights: tuple[float, ...] = (-0.15, 0.15, 0.45, 0.72)
    required_clearance_floor_heights: float = 1.0
    structural_bin_deg: float = 0.5
    structural_refine_band_deg: float = 7.0
    structural_support_min: float = 0.08
    improvement_ratio: float = 1.2
    axis_confidence_min: float = 0.12
    no_op_deadband_deg: float = 1.0


@dataclass(frozen=True, slots=True)
class HeadingScore:
    """How walkable a heading is on one map."""

    yaw_deg: float
    admissible: bool
    support_fraction: float
    normalized_height_error: float
    floor_alignment: float
    tube_clearance_floor_heights: float
    supported_reach_floor_heights: float
    score: float
    reason: str


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """How walkable a heading is on a small and a larger map."""

    yaw_deg: float
    signed_yaw_deg: float
    combined_score: float
    low: HeadingScore
    high: HeadingScore


def score_candidate(low: Surface, high: Surface, yaw_deg: float, config: OrientationConfig) -> CandidateScore:
    """Score a heading on both maps; the worse of the two counts."""
    low_score = score_heading(*low, yaw_deg, config)
    high_score = score_heading(*high, yaw_deg, config)
    combined = min(low_score.score, high_score.score) if low_score.admissible and high_score.admissible else 0.0
    return CandidateScore(yaw_deg, float((yaw_deg + 180.0) % 360.0 - 180.0), combined, low_score, high_score)


def score_heading(
    distance: np.ndarray, normals: np.ndarray, floor_height: float, yaw_deg: float, config: OrientationConfig
) -> HeadingScore:
    """Score a heading on one map."""
    yaw = np.deg2rad(yaw_deg)
    forward = np.array((np.sin(yaw), 0.0, np.cos(yaw)), np.float32)
    lateral = np.array((np.cos(yaw), 0.0, -np.sin(yaw)), np.float32)
    distances = np.linspace(
        config.path_start_floor_heights * floor_height,
        config.path_end_floor_heights * floor_height,
        config.path_samples,
    )
    body = config.body_radius_floor_heights * floor_height
    offsets = np.linspace(-body, body, config.footprint_samples)
    centers = distances[:, None, None] * forward + offsets[None, :, None] * lateral
    targets = centers.copy()
    targets[..., 1] = floor_height
    target_radius = np.linalg.norm(targets, axis=-1)
    directions = targets / np.maximum(target_radius[..., None], 1e-8)
    surface_radius = sample_erp(distance, directions)
    surface_normals = sample_erp(normals, directions)
    surface_points = directions * surface_radius[..., None]
    known = np.isfinite(surface_radius) & (surface_radius > 1e-6)
    radius_error = np.abs(surface_radius - target_radius) / np.maximum(target_radius, 1e-6)
    height_error = np.abs(surface_points[..., 1] - floor_height) / floor_height
    floor_alignment = np.abs(surface_normals[..., 1])
    supported = (
        known
        & (radius_error <= config.support_radius_tolerance)
        & (height_error <= config.support_height_tolerance)
        & (floor_alignment >= config.support_alignment_min)
    )
    per_step = supported.mean(axis=1)
    support_fraction = float(per_step.mean())
    prefix = np.cumprod(per_step >= config.step_support_min)
    supported_reach = float(distances[int(prefix.sum()) - 1] / floor_height) if prefix.sum() else 0.0
    tube_radius = config.tube_radius_floor_heights * floor_height
    tube_offsets = np.linspace(-tube_radius, tube_radius, 3)
    levels = np.asarray(config.tube_levels_floor_heights, np.float32) * floor_height
    tube = distances[:, None, None, None] * forward + tube_offsets[None, :, None, None] * lateral
    tube = np.broadcast_to(tube, (len(distances), len(tube_offsets), len(levels), 3)).copy()
    tube[..., 1] = levels[None, None, :]
    tube_radius = np.linalg.norm(tube, axis=-1)
    tube_directions = tube / np.maximum(tube_radius[..., None], 1e-8)
    obstacle_radius = sample_erp(distance, tube_directions)
    tube_known = np.isfinite(obstacle_radius) & (obstacle_radius > 1e-6)
    collision = tube_known & (tube_radius >= obstacle_radius * 0.98)
    blocked = collision.any(axis=(1, 2)) | ~tube_known.all(axis=(1, 2))
    first_block = int(np.argmax(blocked)) if blocked.any() else len(distances)
    tube_clearance = float(distances[max(first_block - 1, 0)] / floor_height) if first_block else 0.0
    normalized_height_error = float(np.nanmedian(height_error)) if known.any() else float("inf")
    alignment = float(np.nanmedian(floor_alignment)) if known.any() else 0.0
    admissible = (
        support_fraction >= config.support_fraction_min
        and supported_reach >= config.required_clearance_floor_heights
        and tube_clearance >= config.required_clearance_floor_heights
    )
    reason = "ok" if admissible else ("support" if support_fraction < config.support_fraction_min else "clearance")
    score = min(supported_reach, tube_clearance) * support_fraction * alignment if admissible else 0.0
    return HeadingScore(
        float(yaw_deg % 360.0),
        admissible,
        support_fraction,
        normalized_height_error,
        alignment,
        tube_clearance,
        supported_reach,
        float(score),
        reason,
    )
