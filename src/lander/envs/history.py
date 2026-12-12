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


class ObservationActionHistory(gym.Wrapper):
    """Last ``k`` observations plus one-hot encodings of the last ``k`` actions.

    Layout (``k * (obs_dim + n_actions)`` values, oldest first within each block)::

        [o_(t-k+1), ..., o_t,  onehot(a_(t-k)), ..., onehot(a_(t-1))]

    where ``a_(t-1)`` is the action that led to ``o_t``. At reset the observation block is
    padded with copies of the first observation and the action block is all zeros ("no
    action yet"). The actions are the ones the *agent commanded* (the wrapper sits outside the
    fault wrappers), so a dead engine shows up as "I fired, but nothing happened" in the
    history, never as a direct fault signal. ``docs/js/agent/qnet.js`` builds the same vector.
    """

    def __init__(self, env: gym.Env, k: int = 8) -> None:
        super().__init__(env)
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not isinstance(env.action_space, gym.spaces.Discrete):
            raise TypeError("ObservationActionHistory needs a discrete action space")
        self.k = k
        self.n_actions = int(env.action_space.n)
        space = env.observation_space
        self.obs_dim = int(np.prod(space.shape))
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([np.tile(space.low, k), np.zeros(k * self.n_actions)]).astype(
                np.float32
            ),
            high=np.concatenate([np.tile(space.high, k), np.ones(k * self.n_actions)]).astype(
                np.float32
            ),
            dtype=np.float32,
        )
        self._obs: deque[np.ndarray] = deque(maxlen=k)
        self._actions: deque[np.ndarray] = deque(maxlen=k)

    def _output(self) -> np.ndarray:
        return np.concatenate([*self._obs, *self._actions]).astype(np.float32)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        obs, info = self.env.reset(**kwargs)
        obs = np.asarray(obs, dtype=np.float32)
        self._obs.clear()
        self._obs.extend(obs.copy() for _ in range(self.k))
        self._actions.clear()
        self._actions.extend(np.zeros(self.n_actions, dtype=np.float32) for _ in range(self.k))
        return self._output(), info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        onehot = np.zeros(self.n_actions, dtype=np.float32)
        onehot[int(action)] = 1.0
        self._actions.append(onehot)
        self._obs.append(np.asarray(obs, dtype=np.float32).copy())
        return self._output(), reward, terminated, truncated, info
