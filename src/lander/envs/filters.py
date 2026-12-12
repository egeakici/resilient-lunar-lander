"""Sensor filtering: an exponential moving average on the continuous observation dims.

The filter is part of the agent's *perception*, not of the environment: it can be put in
front of any agent at evaluation time (``"models/baseline.pt+filter"`` in the fault suite)
or used during training. Only the 6 continuous dimensions are smoothed; the leg-contact
flags pass through unchanged.

    y_0 = x_0,    y_t = alpha * x_t + (1 - alpha) * y_(t-1)

``alpha = 1`` disables smoothing; small ``alpha`` averages over about ``2 / alpha - 1``
steps, which suppresses noise but adds lag (bad for fast manoeuvres).

The default ``alpha = 0.6`` was chosen on the *validation* seeds, never on the fault-suite
seeds: ``scripts/tune_filter.py`` (results in ``results/filter_tuning.md``) applies the v2
checkpoint-selection rule (best mean landed rate over the validation fault cells while clean
success stays >= 95%) to the baseline network. Smaller alphas cost clean performance.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

CONTINUOUS_DIMS = 6
DEFAULT_FILTER_ALPHA = 0.6


def check_alpha(alpha: float) -> float:
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"filter alpha must be in (0, 1], got {alpha}")
    return float(alpha)


class EMAFilter:
    """Stateful EMA on the first ``dims`` entries of a vector (pure logic, no Gymnasium)."""

    def __init__(self, alpha: float = DEFAULT_FILTER_ALPHA, dims: int = CONTINUOUS_DIMS) -> None:
        self.alpha = check_alpha(alpha)
        self.dims = dims
        self.state: np.ndarray | None = None

    def reset(self) -> None:
        self.state = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        out = x.copy()
        if self.state is None:
            self.state = x[: self.dims].copy()
        else:
            self.state = (self.alpha * x[: self.dims] + (1.0 - self.alpha) * self.state).astype(
                np.float32
            )
        out[: self.dims] = self.state
        return out


class ObservationFilter(gym.ObservationWrapper):
    """Gymnasium wrapper around :class:`EMAFilter` (reset at every episode)."""

    def __init__(self, env: gym.Env, alpha: float = DEFAULT_FILTER_ALPHA) -> None:
        super().__init__(env)
        self.filter = EMAFilter(alpha)

    @property
    def alpha(self) -> float:
        return self.filter.alpha

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        self.filter.reset()
        return super().reset(**kwargs)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self.filter(observation)
