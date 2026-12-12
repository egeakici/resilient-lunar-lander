"""Tests for the web export: JSON weights and replays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from lander.agents.dqn import DQNAgent
from lander.config import AgentConfig
from lander.export.replays import COLUMNS, export_replays
from lander.export.weights import export_model, forward_json, round_sig


def test_round_sig() -> None:
    assert round_sig(np.array([1.234567, -0.000123456, 98765.4321])) == [
        1.2346,
        -0.00012346,
        98765.0,
    ]


@pytest.mark.parametrize(("dueling", "obs_stack"), [(False, 1), (True, 1), (True, 4)])
def test_json_forward_matches_torch(tmp_path: Path, dueling: bool, obs_stack: int) -> None:
    torch.manual_seed(0)
    cfg = AgentConfig(dueling=dueling, hidden_sizes=[32, 24])
    agent = DQNAgent(8 * obs_stack, 4, cfg, training=False, obs_stack=obs_stack)
    ckpt = tmp_path / "m.pt"
    agent.save(ckpt)
    data = export_model(ckpt, tmp_path / "m.json")
    loaded = json.loads((tmp_path / "m.json").read_text())
    assert loaded["arch"] == ("dueling" if dueling else "mlp")
    assert loaded["obs_dim"] == 8 * obs_stack and loaded["obs_stack"] == obs_stack
    obs = np.random.default_rng(1).uniform(-1.5, 1.5, size=(50, 8 * obs_stack)).astype(np.float32)
    with torch.no_grad():
        q_torch = agent.q(torch.as_tensor(obs)).numpy()
    q_json = forward_json(loaded, obs)
    np.testing.assert_allclose(q_json, q_torch, atol=1e-3, rtol=1e-3)
    assert (q_json.argmax(1) == q_torch.argmax(1)).mean() > 0.95
    assert data["layers"]


def test_replay_export(tmp_path: Path) -> None:
    agent = DQNAgent(8, 4, AgentConfig(hidden_sizes=[16]), training=False)
    ckpt = tmp_path / "m.pt"
    agent.save(ckpt)
    data = export_replays(ckpt, "test", "dead_left_engine", tmp_path / "r.json", episodes=2)
    assert data["columns"] == COLUMNS and len(data["episodes"]) == 2
    ep = data["episodes"][0]
    assert len(ep["terrain"]["x"]) == 11 and ep["terrain"]["helipad_y"] == pytest.approx(
        13.333 / 4, abs=1e-3
    )
    assert all(len(f) == len(COLUMNS) for f in ep["frames"])
    assert ep["fault_side"] == "left" and ep["fault_onset"] is not None
    on_disk = json.loads((tmp_path / "r.json").read_text())
    assert on_disk["episodes"][1]["seed"] == ep["seed"] + 1
