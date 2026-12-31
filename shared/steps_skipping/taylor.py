# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Extrapolate final denoiser velocities at the actual noise levels of each output stream."""
from collections import deque
import math

import torch


class TaylorVelocityPredictor:
    """A rolling history of actual outputs for one sampler run. Each schedule includes its terminal sigma."""

    def __init__(self, schedules, start_step, order):
        if order not in (1, 2):
            raise ValueError("Taylor prediction requires order 1 or 2")
        self.order = order
        self.start_step = max(int(start_step), order + 1)
        self.times = tuple(t.detach().cpu().tolist() for t in schedules)
        if not self.times or any(len(t) != len(self.times[0]) for t in self.times):
            raise ValueError("Taylor prediction requires matching schedule lengths")
        self.last_step = len(self.times[0]) - 2
        self.history = deque(maxlen=order + 1)

    def predict(self, step):
        # Never chain guesses or extrapolate the last update. Only real calls enter history.
        if (step < self.start_step or step >= self.last_step or len(self.history) <= self.order
                or self.history[-1][0] != step - 1):
            return None
        outputs = []
        for stream, times in enumerate(self.times):
            prev, last = self.history[-2], self.history[-1]
            t, a, b = times[step], times[prev[0]], times[last[0]]
            if a == b or (t - b) * (b - a) <= 0:
                return None
            # Newton divided differences. For equally spaced anchors these give 2v2-v1 or 3v2-3v1+v0.
            slope = (t - b) / (b - a)
            if self.order == 2:
                older = self.history[0]
                c = times[older[0]]
                if (b - a) * (a - c) <= 0:
                    return None
                correction = (t - b) * (t - a) / (b - c)
                slope += correction / (b - a)
                curvature = correction / (a - c)
                if not math.isfinite(curvature):
                    return None
            if not math.isfinite(slope):
                return None
            v1, v2 = prev[1][stream], last[1][stream]
            predicted = v2.add(v2 - v1, alpha=slope)
            if self.order == 2:
                predicted.add_(older[1][stream] - v1, alpha=curvature)
            outputs.append(predicted)
        return tuple(outputs)

    def observe(self, step, velocities):
        if len(velocities) != len(self.times):
            raise ValueError("Expected one velocity per noise schedule")
        if self.start_step >= self.last_step or step >= self.last_step - 1 or step < self.start_step - self.order - 1:
            return
        # The model can hand back a view of a much larger tensor or reuse graph output storage.
        if len(self.history) == self.history.maxlen:
            self.history.popleft()
        self.history.append((step, tuple(v.detach().to(dtype=torch.float32, copy=True) for v in velocities)))
