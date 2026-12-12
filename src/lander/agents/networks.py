"""Q-networks: a plain MLP and a dueling architecture."""

from __future__ import annotations

import torch
from torch import nn


def mlp(in_dim: int, hidden_sizes: list[int], out_dim: int | None = None) -> nn.Sequential:
    """Linear+ReLU layers for ``hidden_sizes``, optionally followed by a linear output layer."""
    layers: list[nn.Module] = []
    last = in_dim
    for size in hidden_sizes:
        layers += [nn.Linear(last, size), nn.ReLU()]
        last = size
    if out_dim is not None:
        layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """MLP ``obs_dim -> hidden... -> n_actions`` with ReLU activations."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must not be empty")
        self.net = mlp(obs_dim, hidden_sizes, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DuelingQNetwork(nn.Module):
    """Dueling architecture (Wang et al., 2016): ``Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)``.

    The shared trunk uses ``hidden_sizes[:-1]``; the value and advantage streams each have one
    hidden layer of size ``hidden_sizes[-1]``. With ``[256, 256]``: trunk ``obs -> 256``,
    value ``256 -> 256 -> 1``, advantage ``256 -> 256 -> n_actions``.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: list[int]) -> None:
        super().__init__()
        if not hidden_sizes:
            raise ValueError("hidden_sizes must not be empty")
        self.trunk = mlp(obs_dim, hidden_sizes[:-1])
        trunk_out = hidden_sizes[-2] if len(hidden_sizes) > 1 else obs_dim
        self.value = mlp(trunk_out, hidden_sizes[-1:], 1)
        self.advantage = mlp(trunk_out, hidden_sizes[-1:], n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.trunk(obs)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


def build_q_network(
    obs_dim: int, n_actions: int, hidden_sizes: list[int], dueling: bool
) -> nn.Module:
    """Return a :class:`DuelingQNetwork` if ``dueling`` else a :class:`QNetwork`."""
    cls = DuelingQNetwork if dueling else QNetwork
    return cls(obs_dim, n_actions, list(hidden_sizes))
