# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Deciding the next move: ahead, back, or into a side passage."""

import math
from collections.abc import Callable
from typing import NotRequired, TypedDict

import torch

from models.mundus.dev.mask.stitch import face_fill_masks
from models.mundus.dev.nav.constants import (
    LATERAL_MIN_OPENING,
    LIMIT_MASK_MAX,
    LIMIT_RENDER_RES,
    LIMIT_STEP,
    MIN_STEP,
    REACH,
    REACH_MIN_ADVANCE,
    REACH_TOLERANCE,
)
from models.mundus.dev.nav.directions import eval_directions, open_heading
from models.mundus.dev.nav.geom import NavGeometry, nav_geometry
from models.mundus.dev.nav.opening import Anchor, lateral_anchors, lateral_openings
from models.mundus.dev.nav.orientation import Walkability, estimate_orientation
from models.mundus.dev.nav.parallax import land
from models.mundus.dev.nav.step import Probe, adaptive_step
from models.mundus.dev.nav.walls import body_clearance
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.faces import CUBE_FACES
from models.mundus.dev.render.frame import WalkDirection, WalkFrame

TRUNKS: tuple[WalkDirection, ...] = ("POS_Z", "NEG_Z")
SIDES: tuple[WalkDirection, ...] = ("POS_X", "NEG_X")


class Decision(TypedDict):
    """The next move."""

    direction: WalkDirection
    tz: float
    step: float
    probe: Probe
    anchor_dir: NotRequired[WalkDirection]
    anchor_tz: NotRequired[float]
    opening: NotRequired[float]


class Planner:
    """Keeps track of where the camera has been and decides where it goes next."""

    def __init__(
        self,
        renderer: CubemapRenderer,
        radial: torch.Tensor,
        free: dict[WalkDirection, float],
        viable: list[WalkDirection],
        *,
        reach: float,
    ) -> None:
        self.renderer, self.radial = renderer, radial
        self.frame, self.free, self.reach = renderer.frame, free, reach
        self.accumulated: dict[WalkDirection, float] = dict.fromkeys(TRUNKS, 0.0)
        self.saturated: dict[WalkDirection, bool] = {direction: direction not in viable for direction in TRUNKS}
        self.branches_done: set[WalkDirection] = set()
        self.body = body_clearance(radial)

    @classmethod
    def create(cls, radial: torch.Tensor, world: torch.nn.ParameterDict, *, reach: float = REACH) -> "Planner":
        """Plan a walk over the first splats."""
        radial = radial.detach().to(device=world["means"].device, dtype=torch.float32)
        geo = nav_geometry(radial.cpu().numpy())
        frame = walk_frame(radial, geo)
        renderer = CubemapRenderer(splats=world, frame=frame)
        free, viable = eval_directions(renderer.base_c2w, radial, geo, frame)
        return cls(renderer, radial, free, viable, reach=reach)

    def apply(self, decision: Decision) -> None:
        """Take note of a move that was made."""
        direction = decision["direction"]
        if "anchor_tz" in decision:
            self.branches_done.add(direction)
            return
        self.accumulated[direction] = float(decision["tz"])

    def anchor(self, decision: Decision) -> list[float] | None:
        """Return the point a side move starts from, or None for a move along the path."""
        if "anchor_tz" not in decision:
            return None
        return self.frame.translation(decision.get("anchor_dir", "POS_Z"), decision["anchor_tz"])

    def decide(self, bind: Callable[[], None], remaining: int) -> Decision | None:
        """Return the next move, or None when the walk is over.

        Args:
            bind: Gives the renderer the current splats.
            remaining: Moves left; the last ones are kept for the directions not seen yet.
        """
        reserved = self._reserved(bind, remaining)
        if reserved is not None:
            return reserved
        for trunk in TRUNKS:
            if not self._walkable(trunk):
                continue
            bind()
            decision = self._trunk_step(trunk)
            if decision is not None:
                return decision
        return self._lateral(bind)

    def _walkable(self, trunk: WalkDirection) -> bool:
        return not self.saturated[trunk] and self.accumulated[trunk] <= self.reach - REACH_MIN_ADVANCE + REACH_TOLERANCE

    def _reserved(self, bind: Callable[[], None], remaining: int) -> Decision | None:
        if remaining > 1 + len(SIDES):
            return None
        if not (any(self.accumulated.values()) or self.branches_done):
            return None
        while True:
            bind()
            pending: list[tuple[float, WalkDirection, Anchor | None]] = []
            if self._walkable("NEG_Z") and self.accumulated["NEG_Z"] == 0.0:
                origin = self.frame.translation("POS_Z", 0.0)
                backward = lateral_openings(self.renderer, ["NEG_Z"], [origin], *self.body)
                pending.append((float(backward[0, 0]), "NEG_Z", None))
            sides: list[WalkDirection] = [side for side in SIDES if side not in self.branches_done]
            if sides:
                pending.extend(item for item in self._openings(sides) if item[0] >= LATERAL_MIN_OPENING)
            if not pending or remaining > len(pending):
                return None
            opening, direction, anchor = max(pending, key=lambda item: item[0])
            decision = self._trunk_step(direction) if anchor is None else self._side_step(direction, opening, anchor)
            if decision is not None:
                return decision

    def _trunk_step(self, trunk: WalkDirection) -> Decision | None:
        probe: Probe = {}
        step = adaptive_step(
            self.renderer,
            self.radial,
            trunk,
            self.accumulated[trunk],
            free_dist=min(self.free[trunk], self.reach),
            diagnostics=probe,
        )
        if step < MIN_STEP:
            self.saturated[trunk] = True
            return None
        step = self._limit(trunk, self.accumulated[trunk], step, None, probe)
        self.accumulated[trunk] = round(self.accumulated[trunk] + step, 6)
        return {"direction": trunk, "tz": self.accumulated[trunk], "step": step, "probe": probe}

    def _side_step(self, side: WalkDirection, opening: float, anchor: Anchor) -> Decision | None:
        self.branches_done.add(side)
        trunk, tz = anchor
        probe: Probe = {}
        centre = self.frame.translation(trunk, tz)
        step = adaptive_step(
            self.renderer,
            self.radial,
            side,
            0.0,
            free_dist=opening,
            anchor=centre,
            diagnostics=probe,
        )
        if step < MIN_STEP:
            return None
        step = self._limit(side, 0.0, step, centre, probe)
        return {
            "direction": side,
            "tz": step,
            "step": step,
            "anchor_dir": trunk,
            "anchor_tz": tz,
            "opening": opening,
            "probe": probe,
        }

    def _openings(self, sides: list[WalkDirection]) -> list[tuple[float, WalkDirection, Anchor]]:
        anchors = lateral_anchors(self.accumulated)
        centres = [self.frame.translation(trunk, tz) for trunk, tz in anchors]
        best = lateral_openings(self.renderer, sides, centres, *self.body).max(1)
        return [
            (float(value), side, anchors[int(at)])
            for side, value, at in zip(sides, best.values, best.indices, strict=True)
        ]

    def _lateral(self, bind: Callable[[], None]) -> Decision | None:
        while True:
            sides: list[WalkDirection] = [side for side in SIDES if side not in self.branches_done]
            if not sides:
                return None
            bind()
            opening, side, anchor = max(self._openings(sides), key=lambda item: item[0])
            if opening < LATERAL_MIN_OPENING:
                self.branches_done.update(sides)
                return None
            decision = self._side_step(side, opening, anchor)
            if decision is not None:
                return decision

    def _limit(
        self,
        direction: WalkDirection,
        start: float,
        step: float,
        anchor: list[float] | None,
        probe: Probe,
    ) -> float:
        candidates = [step] + [round(k * LIMIT_STEP, 6) for k in range(math.ceil(step / LIMIT_STEP - 1e-6) - 1, 0, -1)]
        blocked = probe.get("clearance_blocked", [])
        candidates = [candidate for candidate in candidates if land(candidate, blocked) == candidate] or [step]
        for candidate in candidates:
            rendered = self.renderer.render_faces(
                list(CUBE_FACES),
                direction,
                round(start + candidate, 6),
                LIMIT_RENDER_RES,
                anchor=anchor,
            )
            mask = max(float(face.mean()) for face in face_fill_masks([rendered[face.name] for face in CUBE_FACES]))
            probe["worst_mask"] = mask
            if mask < LIMIT_MASK_MAX:
                return candidate
        return candidates[-1]


def walk_frame(radial: torch.Tensor, geo: NavGeometry) -> WalkFrame:
    """Return the heading of the walk."""
    distance = radial.detach().cpu().numpy()
    orientation = estimate_orientation(distance)
    structural = orientation.verdict == "canonicalized"
    yaw = orientation.yaw_deg if structural else 0.0
    heading = open_heading(radial, geo, yaw, structural, Walkability(distance))
    return WalkFrame(heading["open_yaw_deg"])
