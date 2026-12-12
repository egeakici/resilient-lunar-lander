"""Tests for networks, replay buffer, schedules and the DQN agent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lander.agents.dqn import DQNAgent
from lander.agents.networks import DuelingQNetwork, QNetwork, build_q_network
from lander.agents.registry import load_agent
from lander.agents.replay_buffer import ReplayBuffer
from lander.agents.schedules import LinearSchedule, epsilon_schedule
from lander.config import AgentConfig


def small_cfg(**kwargs: object) -> AgentConfig:
    base = {"hidden_sizes": [16, 16], "buffer_size": 64, "batch_size": 8, "learning_starts": 8}
    base.update(kwargs)
    return AgentConfig(**base)


# ------------------------------------------------------------------ replay buffer


def test_buffer_wraparound() -> None:
    buf = ReplayBuffer(capacity=5, obs_dim=2, seed=0)
    for i in range(7):
        buf.add(np.full(2, i), i % 4, float(i), np.full(2, i + 1), i == 6)
    assert len(buf) == 5
    assert buf.pos == 2
    # slots 0 and 1 were overwritten by transitions 5 and 6
    assert buf.rewards.tolist() == [5.0, 6.0, 2.0, 3.0, 4.0]
    assert buf.terminated.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]


def test_buffer_sample_shapes_and_dtypes() -> None:
    buf = ReplayBuffer(capacity=10, obs_dim=8, seed=0)
    with pytest.raises(ValueError):
        buf.sample(4)
    for _ in range(3):
        buf.add(np.random.rand(8), 1, 1.0, np.random.rand(8), False)
    batch = buf.sample(32)
    assert batch.obs.shape == (32, 8) and batch.obs.dtype == torch.float32
    assert batch.next_obs.shape == (32, 8)
    assert batch.actions.shape == (32,) and batch.actions.dtype == torch.int64
    assert batch.rewards.shape == (32,) and batch.terminated.shape == (32,)


def test_buffer_state_roundtrip() -> None:
    a = ReplayBuffer(capacity=4, obs_dim=2, seed=1)
    for i in range(6):
        a.add(np.full(2, i), 0, float(i), np.full(2, i), False)
    b = ReplayBuffer(capacity=4, obs_dim=2, seed=99)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.sample(5).rewards, b.sample(5).rewards)


# ------------------------------------------------------------------ networks


@pytest.mark.parametrize("dueling", [False, True])
def test_network_output_shapes(dueling: bool) -> None:
    net = build_q_network(8, 4, [32, 32], dueling)
    assert isinstance(net, DuelingQNetwork if dueling else QNetwork)
    assert net(torch.zeros(5, 8)).shape == (5, 4)
    assert net(torch.zeros(8)).shape == (4,)


def test_dueling_aggregation() -> None:
    net = DuelingQNetwork(8, 4, [16, 16])
    x = torch.randn(6, 8)
    features = net.trunk(x)
    v, adv = net.value(features), net.advantage(features)
    expected = v + adv - adv.mean(dim=1, keepdim=True)
    q = net(x)
    torch.testing.assert_close(q, expected)
    # the mean over actions of Q equals V (identifiability constraint)
    torch.testing.assert_close(q.mean(dim=1, keepdim=True), v)


def test_dueling_single_hidden_layer() -> None:
    assert DuelingQNetwork(8, 4, [16])(torch.zeros(2, 8)).shape == (2, 4)


# ------------------------------------------------------------------ schedules


def test_linear_schedule() -> None:
    s = LinearSchedule(1.0, 0.1, 10)
    assert s(0) == 1.0
    assert s(5) == pytest.approx(0.55)
    assert s(10) == pytest.approx(0.1) and s(1000) == pytest.approx(0.1)


def test_epsilon_schedule_from_fraction() -> None:
    s = epsilon_schedule(1.0, 0.05, 0.12, 500_000)
    assert s.duration == 60_000
    assert s(30_000) == pytest.approx(0.525)
    assert s(60_000) == pytest.approx(0.05)


# ------------------------------------------------------------------ DQN agent


def _agent_with_constant_target(double: bool, value: float = 1.0) -> DQNAgent:
    agent = DQNAgent(2, 3, small_cfg(double=double, gamma=0.9), seed=0)
    for net in (agent.q, agent.target):
        for p in net.parameters():
            torch.nn.init.zeros_(p)
        net.net[-1].bias.data = torch.tensor([value, 2 * value, 0.0])
    return agent


@pytest.mark.parametrize("double", [False, True])
def test_td_targets_terminated_vs_truncated(double: bool) -> None:
    """Terminal transitions have no bootstrap term; truncated (stored as 0) bootstrap."""
    agent = _agent_with_constant_target(double)
    rewards = torch.tensor([1.0, 1.0])
    next_obs = torch.zeros(2, 2)
    terminated = torch.tensor([1.0, 0.0])  # [crash/landing, time-limit truncation]
    targets = agent.td_targets(rewards, next_obs, terminated)
    max_next_q = 2.0
    torch.testing.assert_close(targets, torch.tensor([1.0, 1.0 + 0.9 * max_next_q]))


def test_double_dqn_uses_online_argmax_and_target_value() -> None:
    agent = DQNAgent(2, 3, small_cfg(double=True, gamma=1.0), seed=0)
    for net in (agent.q, agent.target):
        for p in net.parameters():
            torch.nn.init.zeros_(p)
    agent.q.net[-1].bias.data = torch.tensor([0.0, 5.0, 1.0])  # online picks action 1
    agent.target.net[-1].bias.data = torch.tensor([9.0, 2.0, 3.0])  # target values
    t = agent.td_targets(torch.zeros(1), torch.zeros(1, 2), torch.zeros(1))
    assert t.item() == pytest.approx(2.0)  # Q_target(s', argmax online) = 2, not max = 9
    agent.cfg.double = False
    assert agent.td_targets(torch.zeros(1), torch.zeros(1, 2), torch.zeros(1)).item() == 9.0


def test_trainer_stores_only_terminated_flag() -> None:
    agent = DQNAgent(2, 2, small_cfg(), seed=0)
    agent.observe(np.zeros(2), 0, 1.0, np.zeros(2), terminated=False)  # e.g. truncated step
    agent.observe(np.zeros(2), 1, -100.0, np.zeros(2), terminated=True)
    assert agent.buffer.terminated[:2].tolist() == [0.0, 1.0]


def test_learning_and_hard_target_updates() -> None:
    cfg = small_cfg(learning_starts=4, train_freq=2, target_update_interval=10)
    agent = DQNAgent(4, 2, cfg, seed=0)
    losses = []
    for step in range(1, 21):
        loss = agent.observe(np.random.rand(4), step % 2, 1.0, np.random.rand(4), False)
        if loss is not None:
            losses.append(loss)
        if step == 9:
            assert not _same_weights(agent.q, agent.target)
        if step == 10:
            assert _same_weights(agent.q, agent.target)
    assert agent.num_updates == len(losses) == 9  # steps 4, 6, ..., 20
    assert all(np.isfinite(losses))


def test_soft_update() -> None:
    agent = DQNAgent(4, 2, small_cfg(tau=0.5), seed=0)
    with torch.no_grad():
        for p in agent.target.parameters():
            p.zero_()
    online = [p.clone() for p in agent.q.parameters()]
    agent.soft_update(0.5)
    for t, o in zip(agent.target.parameters(), online, strict=True):
        torch.testing.assert_close(t, 0.5 * o)


def test_epsilon_greedy_explores() -> None:
    agent = DQNAgent(4, 4, small_cfg(), seed=0, training=False)
    obs = np.zeros(4, dtype=np.float32)
    greedy = agent.act(obs)
    assert all(agent.act(obs) == greedy for _ in range(20))
    random_actions = {agent.act(obs, explore=True, epsilon=1.0) for _ in range(100)}
    assert random_actions == {0, 1, 2, 3}


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


@pytest.mark.parametrize("dueling", [False, True])
def test_save_load_roundtrip(tmp_path: Path, dueling: bool) -> None:
    agent = DQNAgent(16, 4, small_cfg(dueling=dueling), seed=0, obs_stack=2, variant="x")
    agent.train_steps = 123
    path = tmp_path / "agent.pt"
    agent.save(path, {"experiment": "test"})
    loaded = DQNAgent.load(path)
    obs = np.random.rand(16).astype(np.float32)
    np.testing.assert_allclose(agent.q_values(obs), loaded.q_values(obs), rtol=1e-6)
    assert loaded.obs_stack == 2 and loaded.variant == "x" and loaded.train_steps == 123
    assert loaded.cfg.dueling is dueling
    assert loaded.checkpoint_metadata["experiment"] == "test"
    assert loaded.buffer is None
    via_registry = load_agent(str(path))
    assert via_registry.name == "agent"


def test_training_state_roundtrip() -> None:
    a = DQNAgent(4, 2, small_cfg(learning_starts=2), seed=0)
    for _ in range(10):
        a.observe(np.random.rand(4), 1, 0.5, np.random.rand(4), False)
    b = DQNAgent(4, 2, small_cfg(learning_starts=2), seed=5)
    b.load_training_state(a.training_state())
    assert _same_weights(a.q, b.q) and _same_weights(a.target, b.target)
    assert b.train_steps == 10 and len(b.buffer) == 10
    assert a.learn_step() == pytest.approx(b.learn_step())
