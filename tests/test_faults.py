"""Tests for the fault-injection wrappers."""

from __future__ import annotations

import numpy as np
import pytest

from lander.config import EnvConfig, FaultConfig
from lander.envs.factory import make_env
from lander.envs.faults import (
    MainEngineSputter,
    RandomFaults,
    SensorDelay,
    SensorNoise,
    SideEngineFailure,
    make_fault_model,
)


def env_with(fault: FaultConfig, **kwargs: object):
    return make_env(EnvConfig(faults=fault, **kwargs))


def executed_actions(env, action: int, n: int, seed: int = 0) -> tuple[list[int], list[dict]]:
    """Send ``action`` ``n`` times (across episodes) and collect executed actions and infos."""
    executed, infos = [], []
    env.reset(seed=seed)
    episode = 0
    while len(executed) < n:
        _, _, terminated, truncated, info = env.step(action)
        executed.append(info["executed_action"])
        infos.append(info)
        if terminated or truncated:
            episode += 1
            env.reset(seed=seed + episode)
    return executed, infos


def test_dead_left_engine_blocks_only_action_1() -> None:
    fault = FaultConfig(type="side_engine", side="left", severity=1.0, onset_min=0, onset_max=0)
    env = env_with(fault)
    assert set(executed_actions(env, 1, 200)[0]) == {0}
    assert set(executed_actions(env, 3, 200)[0]) == {3}
    assert set(executed_actions(env, 2, 50)[0]) == {2}


def test_dead_right_engine_blocks_only_action_3() -> None:
    fault = FaultConfig(type="side_engine", side="right", severity=1.0, onset_min=0, onset_max=0)
    env = env_with(fault)
    assert set(executed_actions(env, 3, 200)[0]) == {0}
    assert set(executed_actions(env, 1, 200)[0]) == {1}


def test_partial_side_failure_rate() -> None:
    fault = FaultConfig(type="side_engine", side="left", severity=0.5, onset_min=0, onset_max=0)
    executed, _ = executed_actions(env_with(fault), 1, 3000)
    assert np.mean(np.array(executed) == 1) == pytest.approx(0.5, abs=0.04)


def test_random_side_is_sampled_per_episode_and_reported() -> None:
    env = env_with(FaultConfig(type="side_engine", side="random", onset_min=0, onset_max=0))
    sides = {env.reset(seed=s)[1]["fault_side"] for s in range(40)}
    assert sides == {"left", "right"}


@pytest.mark.parametrize("severity", [0.5, 1.0])
def test_sputter_rate_close_to_p(severity: float) -> None:
    fault = FaultConfig(type="main_sputter", severity=severity, onset_min=0, onset_max=0)
    executed, _ = executed_actions(env_with(fault), 2, 4000)
    p = severity * 0.8
    assert np.mean(np.array(executed) == 0) == pytest.approx(p, abs=0.04)
    assert set(executed) <= {0, 2}


def test_sputter_leaves_other_actions_alone() -> None:
    fault = FaultConfig(type="main_sputter", severity=1.0, onset_min=0, onset_max=0)
    assert set(executed_actions(env_with(fault), 1, 300)[0]) == {1}


def test_sputter_never_kills_main_engine() -> None:
    with pytest.raises(ValueError):
        make_fault_model("main_sputter", 1.0, FaultConfig(max_sputter=1.0))


def paired_rollouts(fault: FaultConfig, steps: int = 40, seed: int = 11):
    """Clean and faulty observations from the same scenario and action sequence."""
    clean_env, fault_env = env_with(FaultConfig()), env_with(fault)
    clean = [clean_env.reset(seed=seed)[0]]
    faulty = [fault_env.reset(seed=seed)[0]]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        a = int(rng.integers(4))
        o1, _, t1, tr1, _ = clean_env.step(a)
        o2, _, t2, tr2, info = fault_env.step(a)
        clean.append(o1)
        faulty.append(o2)
        if t1 or tr1:
            break
    return np.array(clean), np.array(faulty), info


def test_sensor_noise_only_continuous_dims() -> None:
    fault = FaultConfig(type="sensor_noise", severity=1.0, onset_min=0, onset_max=0)
    clean, noisy, _ = paired_rollouts(fault, steps=60)
    np.testing.assert_array_equal(clean[:, 6:], noisy[:, 6:])  # leg flags untouched
    diff = noisy[:, :6] - clean[:, :6]
    assert np.all(np.abs(diff) > 0)
    assert diff.std() == pytest.approx(0.5, rel=0.2)  # sigma = 1.0 * max_sigma


def test_sensor_delay_returns_past_observation() -> None:
    fault = FaultConfig(type="sensor_delay", severity=0.3, onset_min=0, onset_max=0)  # k = 3
    clean, delayed, _ = paired_rollouts(fault, steps=30)
    k = 3
    for t in range(len(clean)):
        np.testing.assert_array_equal(delayed[t], clean[max(t - k, 0)])


def test_onset_timing() -> None:
    fault = FaultConfig(type="side_engine", side="left", severity=1.0, onset_min=10, onset_max=10)
    env = env_with(fault)
    _, info = env.reset(seed=0)
    assert info["fault_onset"] == 10 and info["fault_active"] is False
    executed, active = [], []
    for _ in range(15):
        _, _, terminated, truncated, info = env.step(1)
        executed.append(info["executed_action"])
        active.append(info["fault_active"])
        assert not (terminated or truncated)
    assert executed == [1] * 10 + [0] * 5  # steps 0..9 unaffected, blocked from step 10 on
    assert active == [False] * 9 + [True] * 6  # reported after the step counter advances


def test_delay_buffer_runs_before_onset() -> None:
    """When a delay activates mid-flight it immediately serves k-step-old observations."""
    fault = FaultConfig(type="sensor_delay", severity=0.2, onset_min=5, onset_max=5)  # k = 2
    clean, delayed, _ = paired_rollouts(fault, steps=12)
    np.testing.assert_array_equal(delayed[:5], clean[:5])
    for t in range(5, len(clean)):
        np.testing.assert_array_equal(delayed[t], clean[t - 2])


def test_onset_is_sampled_in_range_and_seeded() -> None:
    env = env_with(FaultConfig(type="sensor_noise", onset_min=20, onset_max=40))
    onsets = [env.reset(seed=s)[1]["fault_onset"] for s in range(200)]
    assert min(onsets) >= 20 and max(onsets) <= 40 and len(set(onsets)) > 10
    assert onsets[:5] == [env.reset(seed=s)[1]["fault_onset"] for s in range(5)]


@pytest.mark.parametrize(
    "fault_type", ["side_engine", "main_sputter", "sensor_noise", "sensor_delay", "random"]
)
def test_info_keys_present(fault_type: str) -> None:
    env = env_with(FaultConfig(type=fault_type, severity=0.5))
    _, info = env.reset(seed=0)
    for key in ("fault_type", "fault_active", "fault_severity"):
        assert key in info
    _, _, _, _, info = env.step(0)
    for key in ("fault_type", "fault_active", "fault_severity"):
        assert key in info


def test_observation_shape_unchanged_and_reward_unchanged() -> None:
    fault = FaultConfig(type="sensor_noise", severity=1.0, onset_min=0, onset_max=0)
    clean_env, noisy_env = env_with(FaultConfig()), env_with(fault)
    o1, _ = clean_env.reset(seed=3)
    o2, _ = noisy_env.reset(seed=3)
    assert o1.shape == o2.shape == (8,)
    for _ in range(20):
        _, r1, *_ = clean_env.step(2)
        _, r2, *_ = noisy_env.step(2)
        assert r1 == r2


def test_severity_zero_is_identity() -> None:
    for fault_type in ("side_engine", "main_sputter", "sensor_noise", "sensor_delay"):
        clean, faulty, info = paired_rollouts(FaultConfig(type=fault_type, severity=0.0))
        np.testing.assert_array_equal(clean, faulty)
        assert info["fault_active"] is False


def test_random_faults_distribution() -> None:
    cfg = FaultConfig(type="random", p_none=0.3, severity_min=0.25, severity_max=1.0)
    env = env_with(cfg)
    infos = [env.reset(seed=s)[1] for s in range(600)]
    types = [i["fault_type"] for i in infos]
    assert np.mean([t == "none" for t in types]) == pytest.approx(0.3, abs=0.06)
    assert set(types) == {"none", "side_engine", "main_sputter", "sensor_noise", "sensor_delay"}
    sevs = [i["fault_severity"] for i in infos if i["fault_type"] != "none"]
    assert min(sevs) >= 0.25 and max(sevs) <= 1.0


def test_random_faults_validation() -> None:
    env = make_env(EnvConfig())
    with pytest.raises(ValueError):
        RandomFaults(env, FaultConfig(type="random", random_types=["bogus"]))
    with pytest.raises(ValueError):
        RandomFaults(env, FaultConfig(type="random", severity_min=0.9, severity_max=0.1))


def test_wrapper_classes_direct_use() -> None:
    base = make_env(EnvConfig())
    for wrapper in (
        SideEngineFailure(base, 1.0, "left"),
        MainEngineSputter(base, 0.5),
        SensorNoise(base, 0.5),
        SensorDelay(base, 0.5),
    ):
        obs, info = wrapper.reset(seed=0)
        assert obs.shape == (8,) and "fault_type" in info
        wrapper.step(0)
    with pytest.raises(ValueError):
        SensorNoise(base, severity=1.5)
    with pytest.raises(ValueError):
        SideEngineFailure(base, side="up")
