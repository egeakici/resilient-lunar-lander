"""Observation history (frame stacking) wrapper."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np


class ObservationHistory(gym.ObservationWrapper):
    """Concatenate the last ``k`` observations, oldest first: ``obs_dim`` becomes ``k * 8``.

    At reset the history is padded with copies of the first observation. With a history the
    agent can infer dynamics (e.g. that the main engine did not respond) and so detect faults.
    """

    def __init__(self, env: gym.Env, k: int = 4) -> None:
        super().__init__(env)
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k
        space = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.tile(space.low, k), high=np.tile(space.high, k), dtype=np.float32
        )
        self._frames: deque[np.ndarray] = deque(maxlen=k)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        self._frames.clear()
        return super().reset(**kwargs)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        if not self._frames:
            self._frames.extend(obs.copy() for _ in range(self.k))
        else:
            self._frames.append(obs.copy())
        return np.concatenate(self._frames).astype(np.float32)
