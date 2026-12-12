"""Tests for the env factory, outcome metrics, history wrapper and engine directions."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from lander.agents.baselines import HeuristicAgent, RandomAgent
from lander.config import EnvConfig, FaultConfig
from lander.envs.factory import make_env
from lander.envs.faults import FaultInjection
from lander.envs.history import ObservationHistory
from lander.envs.metrics import EpisodeMetrics
from lander.evaluation.evaluate import run_episode, summarize


def test_factory_default_env() -> None:
    env = make_env(EnvConfig())
    assert isinstance(env, EpisodeMetrics)
    assert env.observation_space.shape == (8,)
    assert env.action_space.n == 4
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    env.close()


def test_factory_wrapper_order_with_faults_and_history() -> None:
    cfg = EnvConfig(obs_stack=4, faults=FaultConfig(type="sensor_noise", severity=0.5))
    env = make_env(cfg)
    assert isinstance(env, ObservationHistory)
    assert isinstance(env.env, FaultInjection)
    assert isinstance(env.env.env, EpisodeMetrics)
    assert env.observation_space.shape == (32,)
    obs, info = env.reset(seed=1)
    assert obs.shape == (32,)
    assert info["fault_type"] == "sensor_noise"
    env.close()


def test_factory_max_episode_steps_truncates() -> None:
    env = make_env(EnvConfig(max_episode_steps=5))
    env.reset(seed=0)
    for _ in range(5):
        *_, terminated, truncated, info = env.step(0)
        if terminated:
            pytest.skip("episode terminated before the time limit")
    assert truncated
    assert info["episode"]["truncated"] and not info["episode"]["crashed"]
    env.close()


def test_metrics_counts_engine_frames_and_return() -> None:
    env = make_env(EnvConfig())
    env.reset(seed=3)
    actions = [2, 2, 1, 3, 0] * 400
    total = 0.0
    for a in actions:
        _, r, terminated, truncated, info = env.step(a)
        total += r
        if terminated or truncated:
            break
    ep = info["episode"]
    n = ep["length"]
    executed = actions[:n]
    assert ep["main_engine_frames"] == executed.count(2)
    assert ep["side_engine_frames"] == executed.count(1) + executed.count(3)
    assert ep["return"] == pytest.approx(total)
    env.close()


def test_random_agent_crashes_and_heuristic_lands() -> None:
    env = make_env(EnvConfig())
    crash = run_episode(env, RandomAgent(seed=0), seed=0)
    assert crash["crashed"] and not crash["landed"]
    assert crash["return"] < 0
    records = [run_episode(env, HeuristicAgent(), seed=s) for s in range(5)]
    stats = summarize(records)
    assert stats["landed_rate"] >= 0.6
    for r in records:
        assert not (r["landed"] and r["crashed"])
        if r["landed"]:
            assert r["terminated"]
    env.close()


def test_crash_flag_matches_minus_100_reward() -> None:
    """A crash ends with the env's -100 terminal reward; a landing with +100."""
    env = make_env(EnvConfig())
    for seed in range(3):
        env.reset(seed=seed)
        agent = HeuristicAgent() if seed else RandomAgent(seed=seed)
        obs, _ = env.reset(seed=seed)
        while True:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs))
            if terminated or truncated:
                break
        ep = info["episode"]
        if ep["crashed"]:
            assert reward == -100
        if ep["landed"]:
            assert reward == 100
    env.close()


def test_history_wrapper_stacks_oldest_first() -> None:
    env = ObservationHistory(gym.make("LunarLander-v3"), k=3)
    first, _ = env.reset(seed=0)
    np.testing.assert_array_equal(first[:8], first[16:])  # padded with the first obs
    second, *_ = env.step(0)
    third, *_ = env.step(0)
    np.testing.assert_array_equal(third[8:16], second[16:])  # shifted by one frame
    np.testing.assert_array_equal(third[:8], first[16:])
    env.close()


def _rollout(action: int, steps: int = 15, seed: int = 7) -> np.ndarray:
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        obs, *_ = env.step(action)
    env.close()
    return obs


def test_side_engine_directions() -> None:
    """Action 1 ("left engine") pushes towards -x and rotates CCW; action 3 the opposite.

    Same seed -> same terrain, initial push and engine dispersion draws, so the difference to
    the no-op rollout is caused by the side engine alone. obs[2] = vx, obs[4] = angle
    (Box2D: positive angle = counter-clockwise). The website maps the left arrow key to action 1.
    """
    noop, left, right = _rollout(0), _rollout(1), _rollout(3)
    assert left[2] < noop[2] < right[2]
    assert left[4] > noop[4] > right[4]
