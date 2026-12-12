"""Reference agents: uniformly random and Gymnasium's hand-written heuristic controller."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic


class Agent:
    """Minimal agent interface shared by baselines and DQN agents."""

    name = "agent"
    obs_stack = 1
    action_history = False  # input also holds the last obs_stack actions (one-hot)
    filter_alpha: float | None = None  # EMA sensor filter put in front of the agent

    def reset(self) -> None:
        """Called at the start of every episode."""

    def act(self, obs: np.ndarray, explore: bool = False) -> int:
        """Return an action for observation ``obs``."""
        raise NotImplementedError


class RandomAgent(Agent):
    """Samples actions uniformly at random."""

    name = "random"

    def __init__(self, n_actions: int = 4, seed: int | None = None) -> None:
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, explore: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))


class HeuristicAgent(Agent):
    """Wraps ``gymnasium.envs.box2d.lunar_lander.heuristic`` (a PD-style controller).

    The heuristic only uses the env to check ``env.unwrapped.continuous``, so a stub is passed
    and the agent works on any (possibly corrupted) 8-dim observation.
    """

    name = "heuristic"

    def __init__(self) -> None:
        self._env_stub: Any = SimpleNamespace(unwrapped=SimpleNamespace(continuous=False))

    def act(self, obs: np.ndarray, explore: bool = False) -> int:
        return int(heuristic(self._env_stub, np.asarray(obs, dtype=np.float64)))
