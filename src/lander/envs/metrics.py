"""Episode outcome metrics for LunarLander.

The outcome flags follow ``gymnasium/envs/box2d/lunar_lander.py`` (``LunarLander.step``):

* the env terminates with reward -100 when ``game_over`` is set (the lander *body* touched
  the ground, set by ``ContactDetector.BeginContact``) or when ``abs(state[0]) >= 1``
  (the lander left the viewport horizontally) -> ``crashed``;
* it terminates with reward +100 when ``not lander.awake`` (Box2D put the lander to sleep
  because it came to rest) -> ``landed``, unless it also crashed on the same step (the env
  would still give +100 then; this is practically impossible, a body that just made contact
  is moving, and we count it as a crash);
* episodes that hit the time limit (``truncated``) are neither landed nor crashed.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

SUCCESS_THRESHOLD = 200.0
MAIN_ENGINE_ACTION = 2
SIDE_ENGINE_ACTIONS = (1, 3)


def lander_outcome(env: gym.Env, obs: np.ndarray, terminated: bool) -> tuple[bool, bool]:
    """Return ``(crashed, landed)`` for the step that produced ``obs``.

    Args:
        env: Any (wrapped) LunarLander environment.
        obs: The *true* 8-dim observation returned by the base env for this step.
        terminated: The ``terminated`` flag of this step.
    """
    if not terminated:
        return False, False
    base = env.unwrapped
    crashed = bool(base.game_over) or abs(float(obs[0])) >= 1.0
    landed = (not crashed) and (not base.lander.awake)
    return crashed, landed


class EpisodeMetrics(gym.Wrapper):
    """Track return, length, landing/crash outcome and engine use of each episode.

    Must wrap the base env directly (inside any fault wrapper), so that it sees the true
    observation and the action actually executed after faults. Adds to ``info``:

    * ``executed_action`` at every step,
    * ``episode`` (a dict) on the final step of an episode, with ``return``, ``length``,
      ``terminated``, ``truncated``, ``crashed``, ``landed``, ``success``,
      ``main_engine_frames`` and ``side_engine_frames``.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.episode_return = 0.0
        self.episode_length = 0
        self.main_engine_frames = 0
        self.side_engine_frames = 0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict]:
        self._reset_counters()
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        action = int(action)
        self.episode_return += float(reward)
        self.episode_length += 1
        self.main_engine_frames += int(action == MAIN_ENGINE_ACTION)
        self.side_engine_frames += int(action in SIDE_ENGINE_ACTIONS)
        info = dict(info)
        info["executed_action"] = action
        if terminated or truncated:
            crashed, landed = lander_outcome(self.env, obs, terminated)
            info["episode"] = {
                "return": self.episode_return,
                "length": self.episode_length,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "crashed": crashed,
                "landed": landed,
                "success": self.episode_return >= SUCCESS_THRESHOLD,
                "main_engine_frames": self.main_engine_frames,
                "side_engine_frames": self.side_engine_frames,
            }
        return obs, reward, terminated, truncated, info
