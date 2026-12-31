# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How far a move can go before a risk passes its limit."""

import math

from models.mundus.dev.nav import constants


def crossing(deltas: list[float], masses: list[float], limit: float) -> tuple[float, float]:
    """Return the distance at which a growing risk reaches its limit, and the risk at the end."""
    envelope: list[float] = []
    running = 0.0
    for mass in masses:
        running = max(running, mass / limit)
        envelope.append(running)
    for index, risk in enumerate(envelope):
        if risk > 1.0:
            return _edge(deltas, envelope, index), envelope[-1]
    return constants.NOMINAL_STEP, envelope[-1]


def blocked_stretches(deltas: list[float], embedded: list[float]) -> list[tuple[float, float]]:
    """Return the stretches of a move where the camera would be inside something."""
    risks = [value / constants.CLEARANCE_MAX_FRACTION for value in embedded]
    beyond = deltas[-1] + constants.PARALLAX_GRID
    stretches: list[tuple[float, float]] = []
    index = 0
    while index < len(risks):
        if risks[index] <= 1.0:
            index += 1
            continue
        end = index
        while end < len(risks) and risks[end] > 1.0:
            end += 1
        if end < len(risks) and max(risks[index:end]) <= constants.CLEARANCE_GRAZE_RATIO:
            index = end
            continue
        start = _edge(deltas, risks, index)
        stop = deltas[end + 1] if end + 1 < len(deltas) else beyond
        if stretches and start - stretches[-1][1] < constants.CLEARANCE_MIN_STEP:
            stretches[-1] = (stretches[-1][0], stop)
        else:
            stretches.append((start, stop))
        index = end
    return stretches


def land(step: float, blocked: list[tuple[float, float]]) -> float:
    """Shorten a step that would end inside a blocked stretch."""
    for start, stop in blocked:
        if start < step < stop:
            return start
    return step


def _edge(deltas: list[float], risks: list[float], index: int) -> float:
    if index == 0:
        return 0.0
    left, right = risks[index - 1], risks[index]
    edge = deltas[index - 1] + (1.0 - left) / (right - left) * (deltas[index] - deltas[index - 1])
    return math.floor(edge * constants.PARALLAX_MARGIN * 100) / 100
