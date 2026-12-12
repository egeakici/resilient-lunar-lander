"""Exploration schedules."""

from __future__ import annotations


class LinearSchedule:
    """Linear interpolation from ``start`` to ``end`` over ``duration`` steps, then constant."""

    def __init__(self, start: float, end: float, duration: int) -> None:
        if duration < 0:
            raise ValueError("duration must be >= 0")
        self.start = start
        self.end = end
        self.duration = duration

    def __call__(self, step: int) -> float:
        if self.duration == 0 or step >= self.duration:
            return self.end
        fraction = max(step, 0) / self.duration
        return self.start + fraction * (self.end - self.start)


def epsilon_schedule(
    eps_initial: float, eps_final: float, exploration_fraction: float, total_steps: int
) -> LinearSchedule:
    """Epsilon decays linearly over ``exploration_fraction * total_steps`` env steps."""
    return LinearSchedule(eps_initial, eps_final, int(exploration_fraction * total_steps))
