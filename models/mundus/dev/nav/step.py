# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The length of a move: as far as walls, holes and uncertainty allow."""

from typing import TypedDict

import torch

from models.mundus.dev.nav import constants
from models.mundus.dev.nav.geom import InvalidNavigationError, walk_translation
from models.mundus.dev.nav.parallax import camera_height, land, parallax_step
from models.mundus.dev.nav.uncertainty import tz_uncertainty
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.frame import WalkDirection, WalkFrame


class Probe(TypedDict, total=False):
    """What was measured while a step was chosen."""

    parallax_step: float
    parallax_risk: float
    mass_risk: float
    clearance_risk: float
    clearance_step: float
    clearance_blocked: list[tuple[float, float]]
    uncertainty_step: float
    worst_mask: float


def founder_relative_offset(
    direction: WalkDirection,
    tz: float,
    frame: WalkFrame,
    anchor: list[float] | None = None,
) -> torch.Tensor:
    """Return the position of a move relative to the first point of view."""
    offset = torch.tensor(walk_translation(direction, tz, frame), dtype=torch.float64)
    if not bool(torch.isfinite(offset).all()):
        raise InvalidNavigationError("tz must produce a finite founder-relative offset")
    if anchor is not None:
        anchor_t = torch.as_tensor(anchor, dtype=torch.float64, device="cpu")
        if anchor_t.shape != (3,):
            raise InvalidNavigationError("anchor must contain exactly three values")
        if not bool(torch.isfinite(anchor_t).all()):
            raise InvalidNavigationError("anchor values must be finite")
        offset += anchor_t
    return offset


def envelope_reach(direction: WalkDirection, frame: WalkFrame, anchor: list[float] | None = None) -> float:
    """Return how far a move can go without leaving the surroundings of the first point of view."""
    origin = founder_relative_offset(direction, 0.0, frame, anchor)
    axis = founder_relative_offset(direction, 1.0, frame)
    projection = float(origin @ axis)
    origin_sq = float(origin @ origin)
    if origin_sq > constants.FOUNDER_ENVELOPE * constants.FOUNDER_ENVELOPE:
        return 0.0
    discriminant = projection * projection + constants.FOUNDER_ENVELOPE * constants.FOUNDER_ENVELOPE - origin_sq
    if discriminant <= 0:
        return 0.0
    return max(-projection + discriminant**0.5, 0.0)


def inside_founder_envelope(
    direction: WalkDirection,
    tz: float,
    frame: WalkFrame,
    anchor: list[float] | None = None,
    tolerance: float = 1e-6,
) -> bool:
    """Say whether a move stays within those surroundings."""
    return bool(founder_relative_offset(direction, tz, frame, anchor).norm() <= constants.FOUNDER_ENVELOPE + tolerance)


def adaptive_step(
    renderer: CubemapRenderer,
    radial_erp: torch.Tensor,
    direction: WalkDirection,
    accumulated_tz: float,
    *,
    free_dist: float,
    anchor: list[float] | None = None,
    threshold: float = constants.UNCERTAINTY_DEFICIT_MAX,
    diagnostics: Probe | None = None,
) -> float:
    """Choose the length of the next step, or 0 when there is no room."""
    reach = envelope_reach(direction, renderer.frame, anchor)
    hard = min(
        constants.NOMINAL_STEP,
        max(free_dist - accumulated_tz, 0.0),
        max(reach - accumulated_tz, 0.0),
    )
    if hard <= constants.STEP_MIN:
        return hard
    safe, clear, risks = parallax_step(renderer, direction, accumulated_tz, anchor, camera_height(radial_erp))
    if diagnostics is not None:
        diagnostics["parallax_step"] = safe
        diagnostics["parallax_risk"] = risks["parallax_risk"]
        diagnostics["mass_risk"] = risks["mass_risk"]
        diagnostics["clearance_risk"] = risks["clearance_risk"]
        diagnostics["clearance_step"] = risks["clearance_step"]
        diagnostics["clearance_blocked"] = risks["clearance_blocked"]
    if clear < constants.CLEARANCE_MIN_STEP:
        return 0.0
    blocked = risks["clearance_blocked"]
    hard = min(hard, clear)
    if hard <= constants.STEP_MIN:
        return land(hard, blocked)
    if safe < constants.MIN_USEFUL:
        return land(safe, blocked)
    limit = min(hard, max(safe, constants.RISK_STEP_FLOOR))
    uncertain = tz_uncertainty(
        renderer,
        direction,
        accumulated_tz,
        limit,
        threshold,
        anchor=anchor,
    )
    if diagnostics is not None:
        diagnostics["uncertainty_step"] = uncertain
    return land(min(hard, max(uncertain, constants.RISK_STEP_FLOOR)), blocked)
