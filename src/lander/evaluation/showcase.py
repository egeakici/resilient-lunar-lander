"""Showcase scenarios shared by the website replays and the README GIFs.

Both use **the same fault settings and the same episode seeds** (7000000, 7000001, ...), so a
GIF is literally one of the replay episodes. Fault onsets are sampled from [0, 150] exactly
as in the fault suite (an earlier version fixed the GIF onset at step 30 and used a different
seed, which is why a GIF could crash while most replays landed).

**Representative episode** (the one shown as a GIF): among the N showcase episodes of an
agent, take the majority outcome (landed or not; ties count as landed), and among the
episodes with that outcome the one with the median return (the lower median for an even
count, so the choice is always one episode and never a near-tie decided by rounding: the
two middle returns are always equally far from their average). So a GIF shows
what the agent *typically* does in that scenario, neither its best nor its worst flight; the
landed count over all N episodes is logged next to it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lander.config import FaultConfig
from lander.utils.seeding import episode_seeds

SEED_BASE = 7_000_000
EPISODES = 10

# name -> (label, fault). Severities sit at the edge of the recoverable range found by the
# fault-suite analysis (results/fault_analysis.md), where robustness training can matter.
SCENARIOS: dict[str, tuple[str, FaultConfig]] = {
    "clean": ("No faults", FaultConfig()),
    "dead_left_engine": (
        "Left thruster dies mid-flight",
        FaultConfig(type="side_engine", side="left", severity=1.0),
    ),
    "sputter": (
        "Main engine misfires 40% of the time",
        FaultConfig(type="main_sputter", severity=0.5),
    ),
    "noise": ("Sensor noise (sigma = 0.25)", FaultConfig(type="sensor_noise", severity=0.5)),
}


def showcase_seeds(episodes: int = EPISODES, seed_base: int = SEED_BASE) -> list[int]:
    """Episode seeds of the showcase scenarios."""
    return episode_seeds(seed_base, episodes)


def representative_index(outcomes: list[dict[str, Any]]) -> int:
    """Index of the representative episode (see the module docstring).

    Args:
        outcomes: Per-episode records with ``landed`` and ``return`` keys.
    """
    if not outcomes:
        raise ValueError("no episodes")
    landed = np.array([bool(o["landed"]) for o in outcomes])
    majority = landed.sum() * 2 >= len(landed)
    idx = np.flatnonzero(landed == majority)
    returns = np.array([float(outcomes[i]["return"]) for i in idx])
    order = np.argsort(returns, kind="stable")
    return int(idx[order[(len(order) - 1) // 2]])
