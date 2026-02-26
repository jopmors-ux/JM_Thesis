"""
algorithms/common/scheduler.py
-------------------------------
Simple annealing schedules for entropy coefficients, ε-greedy,
PER β, and learning rates.
"""

from __future__ import annotations
import math


class LinearSchedule:
    """Linearly interpolates from `start` to `end` over `n_steps` steps."""

    def __init__(self, start: float, end: float, n_steps: int):
        self._start   = start
        self._end     = end
        self._n_steps = max(n_steps, 1)
        self._step    = 0

    def value(self) -> float:
        t = min(self._step / self._n_steps, 1.0)
        return self._start + t * (self._end - self._start)

    def step(self) -> float:
        v = self.value()
        self._step += 1
        return v

    def reset(self):
        self._step = 0


class ExponentialSchedule:
    """Decays from `start` toward `end` with a given `decay` factor per step."""

    def __init__(self, start: float, end: float, decay: float):
        self._start = start
        self._end   = end
        self._decay = decay
        self._step  = 0

    def value(self) -> float:
        return self._end + (self._start - self._end) * math.exp(
            -self._step / self._decay
        )

    def step(self) -> float:
        v = self.value()
        self._step += 1
        return v

    def reset(self):
        self._step = 0


class ConstantSchedule:
    """Returns a fixed value; used to disable scheduling."""

    def __init__(self, value: float):
        self._v = value

    def value(self) -> float:
        return self._v

    def step(self) -> float:
        return self._v

    def reset(self):
        pass
