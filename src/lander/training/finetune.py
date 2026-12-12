"""Initialise a DQN agent from a trained checkpoint (fine-tuning).

When the new agent sees a wider input than the source network (an observation history, with
or without action history), the source's first-layer weights are copied into the columns of
the *newest* observation and all other input columns start at zero. The new network then
computes exactly the same Q-values as the source on every input, so fine-tuning starts from
the source's behaviour and only learns to use the extra inputs where they help (the zero
columns still receive gradients, because the inputs feeding them are non-zero).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from lander.agents.dqn import DQNAgent

BASE_OBS_DIM = 8


def newest_obs_columns(agent: DQNAgent, base_dim: int = BASE_OBS_DIM) -> slice:
    """Input columns of the newest observation in ``agent``'s input vector.

    Observation blocks come first, oldest to newest, in both ``ObservationHistory`` and
    ``ObservationActionHistory``, so the newest block is block ``obs_stack - 1``.
    """
    start = (agent.obs_stack - 1) * base_dim
    return slice(start, start + base_dim)


def init_from_checkpoint(agent: DQNAgent, path: str | Path) -> dict[str, Any]:
    """Load ``path`` into ``agent``'s online and target networks (widening the input if needed).

    Raises:
        ValueError: If the architectures differ (dueling flag or hidden sizes), or the input
            cannot be mapped (the source must see a single observation, or the same input).

    Returns:
        A short description of what was loaded (stored in the run's checkpoints).
    """
    ckpt = torch.load(path, map_location=agent.device, weights_only=True)
    src_cfg, meta = ckpt["agent_config"], ckpt["metadata"]
    if bool(src_cfg["dueling"]) != agent.cfg.dueling:
        raise ValueError(
            f"{path}: dueling={src_cfg['dueling']} but the new agent has "
            f"dueling={agent.cfg.dueling}"
        )
    if list(src_cfg["hidden_sizes"]) != list(agent.cfg.hidden_sizes):
        raise ValueError(
            f"{path}: hidden sizes {src_cfg['hidden_sizes']} differ from {agent.cfg.hidden_sizes}"
        )
    src_dim = int(meta["obs_dim"])
    target = agent.q.state_dict()
    widened = False
    new_state = {}
    for key, weight in ckpt["state_dict"].items():
        dst = target[key]
        if weight.shape == dst.shape:
            new_state[key] = weight
            continue
        # Only first-layer weights may differ, and only in their input dimension.
        if weight.ndim != 2 or weight.shape[0] != dst.shape[0] or weight.shape[1] != src_dim:
            raise ValueError(
                f"{path}: cannot map {key} {tuple(weight.shape)} -> {tuple(dst.shape)}"
            )
        if src_dim != BASE_OBS_DIM or meta.get("obs_stack", 1) != 1:
            raise ValueError(f"{path}: input widening needs a single-observation source network")
        expanded = torch.zeros_like(dst)
        expanded[:, newest_obs_columns(agent)] = weight
        new_state[key] = expanded
        widened = True
    agent.q.load_state_dict(new_state)
    agent.hard_update()
    return {
        "init_from": Path(path).as_posix(),
        "init_source_variant": meta.get("variant"),
        "init_widened_input": widened,
    }
