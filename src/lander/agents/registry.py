"""Create agents from a short specification string, and the env each agent expects.

Specs: ``random``, ``heuristic`` or a checkpoint path (``models/baseline.pt``), optionally
followed by ``+filter`` (EMA sensor filter with the default alpha) or ``+filter=0.3``:
``models/baseline.pt+filter`` is the baseline network looking through a sensor filter.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from lander.agents.baselines import Agent, HeuristicAgent, RandomAgent
from lander.agents.dqn import DQNAgent
from lander.config import EnvConfig, FaultConfig
from lander.envs.filters import DEFAULT_FILTER_ALPHA, check_alpha

FILTER_TAG = "+filter"


def parse_spec(spec: str) -> tuple[str, float | None]:
    """Split ``"<base>+filter[=alpha]"`` into ``(base, alpha)`` (``alpha`` is None without it)."""
    if FILTER_TAG not in spec:
        return spec, None
    base, _, rest = spec.partition(FILTER_TAG)
    if rest == "":
        return base, DEFAULT_FILTER_ALPHA
    if not rest.startswith("="):
        raise ValueError(f"bad agent spec {spec!r}: expected '+filter' or '+filter=<alpha>'")
    return base, check_alpha(float(rest[1:]))


def load_agent(spec: str, device: torch.device | str = "cpu", seed: int | None = None) -> Agent:
    """Return the agent for ``spec`` (see the module docstring).

    Checkpoint agents get ``name`` = the file stem (``models/baseline.pt`` -> ``baseline``);
    a filter sets ``agent.filter_alpha`` and adds ``+filter`` to the name.
    """
    base, alpha = parse_spec(spec)
    if base == "random":
        agent: Agent = RandomAgent(seed=seed)
    elif base == "heuristic":
        agent = HeuristicAgent()
    else:
        path = Path(base)
        if not path.is_file():
            raise FileNotFoundError(f"Agent spec {spec!r} is neither random/heuristic nor a file")
        agent = DQNAgent.load(path, device=device)
        agent.name = path.stem
    if alpha is not None:
        agent.filter_alpha = alpha
        agent.name = f"{agent.name}{FILTER_TAG}"
    return agent


def agent_label(spec: str) -> str:
    """Display name of an agent spec: ``models/baseline.pt+filter`` -> ``baseline+filter``."""
    base, alpha = parse_spec(spec)
    name = base if base in ("random", "heuristic") else Path(base).stem
    return name + (FILTER_TAG if alpha is not None else "")


def env_config_for(agent: Agent, faults: FaultConfig | None = None, **kwargs) -> EnvConfig:
    """The :class:`EnvConfig` that feeds ``agent`` the observation format it was trained on.

    Sets ``obs_stack``, ``action_history`` and ``filter_alpha`` from the agent; ``kwargs``
    override other EnvConfig fields.
    """
    return dataclasses.replace(
        EnvConfig(**kwargs),
        obs_stack=getattr(agent, "obs_stack", 1),
        action_history=bool(getattr(agent, "action_history", False)),
        filter_alpha=getattr(agent, "filter_alpha", None),
        faults=faults if faults is not None else FaultConfig(),
    )
