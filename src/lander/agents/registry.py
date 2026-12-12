"""Create agents from a short specification string."""

from __future__ import annotations

from pathlib import Path

import torch

from lander.agents.baselines import Agent, HeuristicAgent, RandomAgent
from lander.agents.dqn import DQNAgent


def load_agent(spec: str, device: torch.device | str = "cpu", seed: int | None = None) -> Agent:
    """Return an agent for ``spec``: ``random``, ``heuristic`` or a path to a ``.pt`` checkpoint.

    Checkpoint agents get ``name`` = the file stem (e.g. ``models/baseline.pt`` -> ``baseline``).
    """
    if spec == "random":
        return RandomAgent(seed=seed)
    if spec == "heuristic":
        return HeuristicAgent()
    path = Path(spec)
    if not path.is_file():
        raise FileNotFoundError(f"Agent spec {spec!r} is neither random/heuristic nor a file")
    agent = DQNAgent.load(path, device=device)
    agent.name = path.stem
    return agent


def agent_label(spec: str) -> str:
    """Short display name for an agent spec."""
    return spec if spec in ("random", "heuristic") else Path(spec).stem
