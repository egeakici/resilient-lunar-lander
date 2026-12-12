"""Tests for seeding, logging, device and JSON utilities."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from lander.utils.device import resolve_device
from lander.utils.jsonio import json_safe, write_json
from lander.utils.logging import CSVLogger
from lander.utils.seeding import derive_seed, episode_seeds, seed_env, set_global_seed


def _draw() -> tuple[float, np.ndarray, torch.Tensor]:
    return random.random(), np.random.rand(3), torch.rand(3)


def test_global_seed_is_deterministic() -> None:
    set_global_seed(123)
    a = _draw()
    set_global_seed(123)
    b = _draw()
    set_global_seed(124)
    c = _draw()
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert torch.equal(a[2], b[2])
    assert a[0] != c[0]


def test_torch_network_init_is_deterministic() -> None:
    set_global_seed(5)
    w1 = torch.nn.Linear(8, 4).weight.detach().clone()
    set_global_seed(5)
    w2 = torch.nn.Linear(8, 4).weight.detach().clone()
    assert torch.equal(w1, w2)


def test_negative_seed_rejected() -> None:
    with pytest.raises(ValueError):
        set_global_seed(-1)


def test_derive_seed_is_stable_and_distinct() -> None:
    assert derive_seed(0, "train_env") == derive_seed(0, "train_env")
    seeds = {derive_seed(s, stream) for s in range(5) for stream in ("train_env", "eval_env")}
    assert len(seeds) == 10
    assert all(0 <= s < 2**31 for s in seeds)


def test_episode_seeds() -> None:
    assert episode_seeds(100, 3) == [100, 101, 102]


def _rollout(seed: int, steps: int = 50) -> np.ndarray:
    env = gym.make("LunarLander-v3")
    obs, _ = seed_env(env, seed)
    trajectory = [obs]
    for _ in range(steps):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        trajectory.append(obs)
        if terminated or truncated:
            break
    env.close()
    return np.stack(trajectory)


def test_seeded_env_rollouts_are_reproducible() -> None:
    np.testing.assert_array_equal(_rollout(42), _rollout(42))
    assert not np.array_equal(_rollout(42)[0], _rollout(43)[0])


def test_csv_logger(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "log.csv"
    with CSVLogger(path) as logger:
        logger.log({"step": 1, "return": -10.5})
        logger.log({"step": 2})  # missing column -> empty cell
        with pytest.raises(KeyError):
            logger.log({"step": 3, "bogus": 1})
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"step": "1", "return": "-10.5"}, {"step": "2", "return": ""}]


def test_resolve_device() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_write_json_is_strict(tmp_path):
    data = {"a": float("nan"), "b": [np.float32(1.5), math.inf], "c": np.int64(3), "d": "x"}
    assert json_safe(data) == {"a": None, "b": [1.5, None], "c": 3, "d": "x"}
    path = write_json(tmp_path / "sub" / "out.json", data)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["c"] == 3
