# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

"""Motion estimates in world coordinates. Time is the viewer's monotonic clock in seconds."""
from dataclasses import dataclass
import math

from .patches import Pose


def _yaw(delta):
    return math.remainder(delta, 2 * math.pi)


@dataclass(frozen=True)
class Plan:
    source: Pose
    target: Pose
    lead: float
    manual: bool = False
    issued: float = 0.

    def candidates(self):
        yield self.target, 1.
        if self.lead:
            # Stay anchored when the full prediction crosses a wall or an unmapped boundary.
            a, b = self.source, self.target
            yield Pose(tuple((x + y) * .5 for x, y in zip(a.position, b.position)),
                       a.yaw + .5 * _yaw(b.yaw - a.yaw), .5 * (a.pitch + b.pitch)), .5
            yield a, 0.


class Predictor:
    def __init__(self, distance):
        self.distance = distance
        self.previous = None
        self.last = None
        self.horizon = 3.9
        self.max_travel = .84
        self.velocity = (0., 0., 0.)
        self.angular = (0., 0.)

    def observe(self, duration):
        # Adapt to resolution, step count and memory profile. Bound the impact of a cold launch.
        self.horizon = min(7., max(2., .7 * self.horizon + .3 * min(duration + .65, 8.)))

    def track(self, pose, seconds, automatic):
        if not math.isfinite(seconds):
            raise ValueError("Invalid sample time")
        prev = self.previous
        self.previous = (pose, seconds)
        if not automatic or prev is None or not .03 <= seconds - prev[1] <= .9:
            self.velocity = (0., 0., 0.)
            self.angular = (0., 0.)
            self.last = pose
            return None
        old, when = prev
        dt = seconds - when
        delta = tuple((b - a) / dt for a, b in zip(old.position, pose.position))
        angular = (_yaw(pose.yaw - old.yaw) / dt, (pose.pitch - old.pitch) / dt)
        # Discard stale inertia on stops and reversals. Extrapolate turns only after two consistent samples.
        blend = .25 if sum(a*b for a, b in zip(delta, self.velocity)) > 0 else 0.
        self.velocity = tuple(blend * a + (1 - blend) * b for a, b in zip(self.velocity, delta))
        turn = [max(-.38, min(.38, b * .35)) if a*b > 0 else 0. for a, b in zip(self.angular, angular)]
        self.angular = angular
        distance = math.dist(pose.position, self.last.position) / self.distance
        angle = math.hypot(_yaw(pose.yaw - self.last.yaw), pose.pitch - self.last.pitch)
        speed = math.hypot(*self.velocity)
        moving = speed > self.distance * .015
        if not moving and angle < .55:
            return None
        if not moving and math.hypot(*pose.position) < self.distance * .05:
            return None
        if distance < .017 and angle < .55:
            return None
        lead = min(self.horizon, self.max_travel * self.distance / speed) if moving else 0.
        predicted = tuple(p + v * lead for p, v in zip(pose.position, self.velocity))
        target = Pose(predicted, pose.yaw + turn[0], max(-1.55, min(1.55, pose.pitch + turn[1])))
        self.last = pose
        return Plan(pose, target, lead, issued=seconds)

    def close(self, a, b):
        return (a is not None and math.dist(a.position, b.position) < .16 * self.distance
                and math.hypot(_yaw(a.yaw - b.yaw), a.pitch - b.pitch) < .52)
