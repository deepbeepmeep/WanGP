# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Aligning the walk with the structure of the place: along a corridor, a street, a wall."""

from dataclasses import dataclass, replace

import numpy as np

from models.mundus.dev.nav.erp_maps import erp_rays, estimate_floor, normalize_distance, radial_normals, resample
from models.mundus.dev.nav.geom import InvalidNavigationError
from models.mundus.dev.nav.heading import CandidateScore, HeadingScore, OrientationConfig, Surface, score_candidate
from models.mundus.dev.nav.heading import score_heading as _score_heading

__all__ = [
    "ANALYSIS_WIDTHS",
    "CandidateScore",
    "HeadingScore",
    "Orientation",
    "OrientationConfig",
    "Walkability",
    "estimate_orientation",
    "refused",
    "select_yaw",
]

ANALYSIS_WIDTHS = (1024, 1536)
DEFAULT_CONFIG = OrientationConfig()


@dataclass(frozen=True, slots=True)
class Orientation:
    """The heading that follows the structure of the place, and the reason for it."""

    verdict: str
    reason: str
    yaw_deg: float
    axis_phase_deg: float
    axis_confidence: float
    structural_support: float
    current_score: float
    best_score: float
    candidates: tuple[CandidateScore, ...] = ()


def estimate_orientation(radial: np.ndarray, config: OrientationConfig = DEFAULT_CONFIG) -> Orientation:
    """Find that heading from the distances of the panorama."""
    if radial.ndim != 2 or radial.shape[1] != 2 * radial.shape[0]:
        raise InvalidNavigationError(f"radial panorama must be 2:1, got {radial.shape}")
    maps = [resample(radial, width) for width in ANALYSIS_WIDTHS]
    try:
        return select_yaw(maps[0], maps[1], config)
    except InvalidNavigationError as error:
        return refused(str(error))


class Walkability:
    """Tells whether a heading can be walked."""

    def __init__(self, radial: np.ndarray, config: OrientationConfig = DEFAULT_CONFIG) -> None:
        self.config = replace(config, step_support_min=config.support_fraction_min)
        self.maps: list[Surface] = []
        for width in ANALYSIS_WIDTHS:
            distance = normalize_distance(resample(radial, width))
            normals = radial_normals(distance)
            self.maps.append((distance, normals, estimate_floor(distance, normals)))

    def admissible(self, yaw_deg: float, terrain: bool = False) -> bool:
        """Say whether a heading has floor and room; `terrain` accepts uneven ground."""
        required = self.config.required_clearance_floor_heights
        for distance, normals, floor in self.maps:
            score = _score_heading(distance, normals, floor, yaw_deg, self.config)
            ground = (
                score.supported_reach_floor_heights >= required
                and score.tube_clearance_floor_heights >= required
                and score.floor_alignment >= self.config.support_alignment_min
            )
            if not (score.admissible or (terrain and ground)):
                return False
        return True


def refused(reason: str) -> Orientation:
    """Return an orientation that keeps the heading of the panorama."""
    return Orientation("refused", reason, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def select_yaw(low_distance: np.ndarray, high_distance: np.ndarray, config: OrientationConfig) -> Orientation:
    """Choose among the four headings of the main axis."""
    low = normalize_distance(low_distance)
    high = normalize_distance(high_distance)
    low_normals = radial_normals(low)
    high_normals = radial_normals(high)
    low_floor = estimate_floor(low, low_normals)
    high_floor = estimate_floor(high, high_normals)
    axis_phase_deg, structural_support = _structural_axis(high, high_normals, config)
    candidates = tuple(
        score_candidate(
            (low, low_normals, low_floor),
            (high, high_normals, high_floor),
            (axis_phase_deg + 90.0 * index) % 360.0,
            config,
        )
        for index in range(4)
    )
    axes = []
    for first, second in ((0, 2), (1, 3)):
        members = (candidates[first], candidates[second])
        winner = max(members, key=lambda item: (item.combined_score, -abs(item.signed_yaw_deg)))
        axes.append((max(item.combined_score for item in members), winner))
    axes.sort(key=lambda item: item[0], reverse=True)
    (best_score, chosen), (other_score, _) = axes
    axis_confidence = (best_score - other_score) / max(best_score, 1e-8) if best_score > 0 else 0.0
    current_low = _score_heading(low, low_normals, low_floor, 0.0, config)
    current_high = _score_heading(high, high_normals, high_floor, 0.0, config)
    current_admissible = current_low.admissible and current_high.admissible
    current_score = min(current_low.score, current_high.score) if current_admissible else 0.0
    improvement = best_score / max(current_score, 1e-8)
    yaw_deg = chosen.signed_yaw_deg
    if best_score <= 0:
        verdict, reason, yaw_deg = "refused", "no_admissible_axis", 0.0
    elif abs(yaw_deg) <= config.no_op_deadband_deg:
        verdict, reason, yaw_deg = "unchanged", "within_deadband", 0.0
    elif current_admissible and improvement < config.improvement_ratio:
        verdict, reason, yaw_deg = "unchanged", "minimum_intervention", 0.0
    elif axis_confidence < config.axis_confidence_min:
        verdict, reason, yaw_deg = "refused", "ambiguous_axis", 0.0
    else:
        verdict, reason = "canonicalized", "structural_supported_axis"
    if verdict == "canonicalized" and abs(yaw_deg) > config.front_quadrant_deg:
        front = min(candidates, key=lambda item: abs(item.signed_yaw_deg))
        if _front_walkable(front, config):
            front_yaw = front.signed_yaw_deg
            verdict, yaw_deg = (
                ("unchanged", 0.0) if abs(front_yaw) <= config.no_op_deadband_deg else ("canonicalized", front_yaw)
            )
            reason = "front_kept"
    return Orientation(
        verdict,
        reason,
        float(yaw_deg),
        float(axis_phase_deg),
        float(axis_confidence),
        float(structural_support),
        float(current_score),
        float(best_score),
        candidates,
    )


def _front_walkable(candidate: CandidateScore, config: OrientationConfig) -> bool:
    required = config.required_clearance_floor_heights
    return all(
        score.support_fraction >= config.front_support_min
        and score.supported_reach_floor_heights >= required
        and score.tube_clearance_floor_heights >= required
        for score in (candidate.low, candidate.high)
    )


def _structural_axis(distance: np.ndarray, normals: np.ndarray, config: OrientationConfig) -> tuple[float, float]:
    rays = erp_rays(*distance.shape)
    valid = (
        np.isfinite(distance)
        & (distance > 0.02)
        & (np.abs(normals[..., 1]) < 0.35)
        & (np.abs(rays[..., 1]) < np.sin(np.deg2rad(50)))
        & (np.linalg.norm(normals, axis=-1) > 0.5)
    )
    if int(valid.sum()) < 1024:
        raise InvalidNavigationError("Structural support is insufficient")
    selected = normals[valid]
    yaw = np.degrees(np.arctan2(selected[:, 0], selected[:, 2])) % 90.0
    bins = max(1, round(90.0 / config.structural_bin_deg))
    histogram, edges = np.histogram(yaw, bins=bins, range=(0.0, 90.0))
    index = int(histogram.argmax())
    peak = 0.5 * (edges[index] + edges[index + 1])
    delta = (yaw - peak + 45.0) % 90.0 - 45.0
    near = np.abs(delta) < config.structural_refine_band_deg
    support = float(near.mean())
    if support < config.structural_support_min:
        raise InvalidNavigationError(f"Structural yaw is weak: {support:.6f}")
    angle = np.deg2rad(yaw[near] * 4.0)
    phase = (np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) / 4.0) % 90.0
    return float(phase), support
