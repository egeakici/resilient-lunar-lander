"""Evaluate an agent for a fixed list of episode seeds."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import gymnasium as gym
import numpy as np
from tqdm import tqdm

from lander.agents.baselines import Agent

FAULT_INFO_KEYS = ("fault_type", "fault_severity", "fault_onset", "fault_side")


def run_episode(
    env: gym.Env,
    agent: Agent,
    seed: int,
    on_step: Callable[[gym.Env, np.ndarray, int, dict], None] | None = None,
) -> dict[str, Any]:
    """Run one greedy episode with reset seed ``seed``.

    Args:
        env: Environment created by :func:`lander.envs.factory.make_env`.
        agent: Agent with ``reset()`` and ``act(obs)``.
        seed: Reset seed (determines terrain, initial push and fault scenario).
        on_step: Optional callback ``(env, obs, action, info)`` after every step.

    Returns:
        The ``EpisodeMetrics`` record plus ``seed`` and the fault info keys.
    """
    agent.reset()
    obs, info = env.reset(seed=seed)
    while True:
        action = agent.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        if on_step is not None:
            on_step(env, obs, action, info)
        if terminated or truncated:
            break
    record = {"seed": seed, **info["episode"]}
    for key in FAULT_INFO_KEYS:
        if key in info:
            record[key] = info[key]
    record.setdefault("fault_type", "none")
    return record


def evaluate_agent(
    agent: Agent,
    env: gym.Env,
    seeds: Iterable[int],
    progress: bool = False,
    desc: str = "eval",
) -> list[dict[str, Any]]:
    """Run one episode per seed and return the per-episode records."""
    seeds = list(seeds)
    iterator = tqdm(seeds, desc=desc, leave=False) if progress else seeds
    return [run_episode(env, agent, seed) for seed in iterator]


def summarize(records: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate per-episode records into mean/std return and outcome rates."""
    if not records:
        raise ValueError("no episodes to summarize")
    returns = np.array([r["return"] for r in records], dtype=np.float64)

    def rate(key: str) -> float:
        return float(np.mean([bool(r[key]) for r in records]))

    return {
        "episodes": len(records),
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "success_rate": rate("success"),
        "landed_rate": rate("landed"),
        "crashed_rate": rate("crashed"),
        "mean_length": float(np.mean([r["length"] for r in records])),
        "mean_main_engine_frames": float(np.mean([r["main_engine_frames"] for r in records])),
        "mean_side_engine_frames": float(np.mean([r["side_engine_frames"] for r in records])),
    }
