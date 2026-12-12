"""Deep Q-Network agent (Mnih et al., 2015) with Double DQN and Dueling options."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lander.agents.baselines import Agent
from lander.agents.networks import build_q_network
from lander.agents.replay_buffer import ReplayBuffer
from lander.agents.schedules import epsilon_schedule
from lander.config import AgentConfig, from_dict

CHECKPOINT_FORMAT = 1


def _make_adam(params: Any, lr: float) -> torch.optim.Adam:
    """Adam with the fused kernel when available (about 3x faster for these small MLPs).

    ``params`` may be a list of tensors or of parameter-group dicts.
    """
    params = list(params)
    try:
        return torch.optim.Adam(params, lr=lr, fused=True)
    except (RuntimeError, TypeError, ValueError):
        return torch.optim.Adam(params, lr=lr)


def parameter_groups(net: torch.nn.Module, obs_dim: int, lr: float, input_lr_scale: float):
    """Optimizer groups: input-layer weights (``lr * input_lr_scale``) and everything else."""
    if input_lr_scale == 1.0:
        return list(net.parameters())
    inputs, rest = [], []
    for _, param in net.named_parameters():
        is_input = param.ndim == 2 and param.shape[1] == obs_dim
        (inputs if is_input else rest).append(param)
    return [{"params": rest, "lr": lr}, {"params": inputs, "lr": lr * input_lr_scale}]


class DQNAgent(Agent):
    """DQN with experience replay, a target network and epsilon-greedy exploration.

    * ``cfg.double``: Double DQN target -- the online network picks ``argmax_a' Q(s', a')``,
      the target network evaluates it (van Hasselt et al., 2016).
    * ``cfg.dueling``: :class:`~lander.agents.networks.DuelingQNetwork`.
    * ``cfg.tau == 1``: hard target update every ``target_update_interval`` env steps;
      ``tau < 1``: Polyak (soft) update after every gradient step.

    Args:
        obs_dim: Observation size (``8 * obs_stack``).
        n_actions: Number of discrete actions.
        cfg: Agent hyperparameters.
        total_steps: Training length, used for the epsilon schedule.
        device: Torch device.
        seed: Seed for exploration and replay sampling.
        training: Allocate the optimizer and replay buffer (``False`` for inference only).
        obs_stack: Number of stacked observations (stored as metadata).
        variant: Name of the variant (stored as metadata).
        action_history: Whether the input also holds the last ``obs_stack`` actions one-hot
            (``ObservationActionHistory``; stored as metadata).
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        cfg: AgentConfig,
        total_steps: int = 1,
        device: torch.device | str = "cpu",
        seed: int | None = None,
        training: bool = True,
        obs_stack: int = 1,
        variant: str = "dqn",
        action_history: bool = False,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.cfg = cfg
        self.device = torch.device(device)
        self.obs_stack = obs_stack
        self.action_history = action_history
        self.variant = variant
        self.name = variant
        self.rng = np.random.default_rng(seed)
        self.train_steps = 0  # env steps this network has been trained for
        self.num_updates = 0

        self.q = build_q_network(obs_dim, n_actions, cfg.hidden_sizes, cfg.dueling).to(self.device)
        self.target = copy.deepcopy(self.q)
        self.target.requires_grad_(False)
        self.epsilon = epsilon_schedule(
            cfg.eps_initial, cfg.eps_final, cfg.exploration_fraction, total_steps
        )
        self.optimizer: torch.optim.Optimizer | None = None
        self.buffer: ReplayBuffer | None = None
        if training:
            groups = parameter_groups(self.q, obs_dim, cfg.learning_rate, cfg.input_lr_scale)
            self.optimizer = _make_adam(groups, cfg.learning_rate)
            buffer_seed = None if seed is None else int(self.rng.integers(2**31))
            self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, self.device, buffer_seed)

    # ---------------------------------------------------------------- acting

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Q-values of all actions for a single observation."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        return self.q(x).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, explore: bool = False, epsilon: float | None = None) -> int:
        """Greedy action, or epsilon-greedy when ``explore`` is set.

        Args:
            obs: Observation.
            explore: Use epsilon-greedy exploration.
            epsilon: Exploration rate; defaults to the schedule value at ``train_steps``.
        """
        if explore:
            eps = self.epsilon(self.train_steps) if epsilon is None else epsilon
            if self.rng.random() < eps:
                return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(obs)))

    # ---------------------------------------------------------------- learning

    @torch.no_grad()
    def td_targets(
        self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor
    ) -> torch.Tensor:
        """``r + gamma * (1 - terminated) * Q_target(s', a*)``.

        ``terminated`` marks true terminal states only (crash / landing): their value is 0.
        Time-limit truncations are stored as non-terminal, so the target bootstraps there.
        """
        if self.cfg.double:
            next_actions = self.q(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target(next_obs).gather(1, next_actions).squeeze(1)
        else:
            next_q = self.target(next_obs).max(dim=1).values
        return rewards + self.cfg.gamma * (1.0 - terminated) * next_q

    def learn_step(self) -> float:
        """One gradient step on a replay minibatch. Returns the Huber loss."""
        if self.buffer is None or self.optimizer is None:
            raise RuntimeError("agent was created with training=False")
        batch = self.buffer.sample(self.cfg.batch_size)
        q_sa = self.q(batch.obs).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
        targets = self.td_targets(batch.rewards, batch.next_obs, batch.terminated)
        loss = F.smooth_l1_loss(q_sa, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.num_updates += 1
        if self.cfg.tau < 1.0:
            self.soft_update(self.cfg.tau)
        return float(loss.item())

    def hard_update(self) -> None:
        """Copy the online weights into the target network."""
        self.target.load_state_dict(self.q.state_dict())

    @torch.no_grad()
    def soft_update(self, tau: float) -> None:
        """Polyak update ``target <- tau * online + (1 - tau) * target``."""
        for t, o in zip(self.target.parameters(), self.q.parameters(), strict=True):
            t.mul_(1.0 - tau).add_(o, alpha=tau)

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> float | None:
        """Store a transition, advance the step counter and learn when due.

        Returns:
            The mean loss if gradient steps were taken at this env step, else ``None``.
        """
        if self.buffer is None:
            raise RuntimeError("agent was created with training=False")
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.train_steps += 1
        step = self.train_steps
        loss = None
        if step >= self.cfg.learning_starts and step % self.cfg.train_freq == 0:
            losses = [self.learn_step() for _ in range(self.cfg.gradient_steps)]
            loss = float(np.mean(losses))
        if self.cfg.tau >= 1.0 and step % self.cfg.target_update_interval == 0:
            self.hard_update()
        return loss

    # ---------------------------------------------------------------- persistence

    def metadata(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "obs_dim": self.obs_dim,
            "obs_stack": self.obs_stack,
            "action_history": self.action_history,
            "n_actions": self.n_actions,
            "train_steps": self.train_steps,
            "arch": "dueling" if self.cfg.dueling else "mlp",
            "double": self.cfg.double,
        }

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        """Save the online network weights, agent config and metadata (inference checkpoint)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "state_dict": self.q.state_dict(),
                "agent_config": dataclasses.asdict(self.cfg),
                "metadata": {**self.metadata(), **(extra or {})},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> DQNAgent:
        """Load an inference checkpoint written by :meth:`save`."""
        ckpt = torch.load(path, map_location=device, weights_only=True)
        meta = ckpt["metadata"]
        agent = cls(
            obs_dim=meta["obs_dim"],
            n_actions=meta["n_actions"],
            cfg=from_dict(AgentConfig, ckpt["agent_config"]),
            device=device,
            training=False,
            obs_stack=meta.get("obs_stack", 1),
            variant=meta.get("variant", "dqn"),
            action_history=bool(meta.get("action_history", False)),
        )
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.hard_update()
        agent.train_steps = meta.get("train_steps", 0)
        agent.q.eval()
        agent.checkpoint_metadata = meta
        return agent

    def training_state(self) -> dict[str, Any]:
        """Everything needed to resume training (networks, optimizer, buffer, RNG)."""
        return {
            "q": self.q.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            "buffer": self.buffer.state_dict() if self.buffer else None,
            "rng": self.rng.bit_generator.state,
            "train_steps": self.train_steps,
            "num_updates": self.num_updates,
        }

    def load_training_state(self, state: dict[str, Any]) -> None:
        """Restore a state produced by :meth:`training_state`."""
        self.q.load_state_dict(state["q"])
        self.target.load_state_dict(state["target"])
        if self.optimizer is not None and state["optimizer"] is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.buffer is not None and state["buffer"] is not None:
            self.buffer.load_state_dict(state["buffer"])
        self.rng.bit_generator.state = state["rng"]
        self.train_steps = int(state["train_steps"])
        self.num_updates = int(state["num_updates"])
