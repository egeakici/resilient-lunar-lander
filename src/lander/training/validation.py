"""Fixed validation set and robustness score for checkpoint selection.

The validation set is a small, fixed fault suite: clean episodes plus a few *recoverable*
(fault, severity) cells, all on seeds ``seed_base, seed_base + 1, ...`` that are disjoint
from the fault suite (3,000,000+), the periodic and final evaluations (1,000,000+) and the
README/website media seeds.

**Robustness score** = mean *landed* rate over the fault cells. A checkpoint is
**eligible** only if its clean success rate (return >= 200) is at least
``min_clean_success`` (default 95%), so robustness can never be bought by giving up the
clean task. Selection prefers eligible checkpoints by score (ties: higher clean success,
then the earlier checkpoint); if no checkpoint is eligible, the one with the highest clean
success is kept. Landed rate rather than success is used for the faults because under a
fault a safe landing matters more than the fuel-dependent return bonus.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from lander.agents.baselines import Agent
from lander.config import FAULT_TYPES, EnvConfig, FaultConfig, ValidationConfig
from lander.envs.factory import make_env
from lander.evaluation.evaluate import evaluate_agent, summarize
from lander.utils.seeding import episode_seeds


def parse_cells(cells: list[str]) -> list[tuple[str, float]]:
    """``["side_engine:1.0", ...]`` -> ``[("side_engine", 1.0), ...]`` (validated)."""
    out = []
    for cell in cells:
        fault, sep, sev = cell.partition(":")
        if not sep or fault not in FAULT_TYPES:
            raise ValueError(f"validation cell {cell!r} must look like '<fault type>:<severity>'")
        severity = float(sev)
        if not 0.0 < severity <= 1.0:
            raise ValueError(f"validation cell {cell!r}: severity must be in (0, 1]")
        out.append((fault, severity))
    return out


def cell_key(fault: str, severity: float) -> str:
    return f"{fault}:{severity:g}"


def run_validation(
    agent: Agent, base_env: EnvConfig, vcfg: ValidationConfig, seed_offset: int = 0
) -> dict[str, Any]:
    """Evaluate ``agent`` on the clean episodes and every validation cell.

    Args:
        agent: Agent to evaluate (greedy).
        base_env: Environment config with the agent's observation format (history, filter);
            its faults are replaced per cell.
        vcfg: Validation settings.
        seed_offset: Added to ``vcfg.seed_base`` (a second, disjoint seed set is used for the
            final evaluation of the selected checkpoint).

    Returns:
        ``clean_success``, ``clean_landed``, ``clean_return``, ``clean`` (all clean stats),
        per-cell ``landed`` and ``success`` rates, ``robust_score``, ``eligible`` and the
        episode counts.
    """
    seed_base = vcfg.seed_base + seed_offset
    clean_env = make_env(dataclasses.replace(base_env, faults=FaultConfig()))
    clean = summarize(
        evaluate_agent(agent, clean_env, episode_seeds(seed_base, vcfg.clean_episodes))
    )
    clean_env.close()
    cells: dict[str, dict[str, float]] = {}
    for fault, severity in parse_cells(vcfg.cells):
        fcfg = FaultConfig(
            type=fault, severity=severity, onset_min=vcfg.onset_min, onset_max=vcfg.onset_max
        )
        env = make_env(dataclasses.replace(base_env, faults=fcfg))
        stats = summarize(
            evaluate_agent(agent, env, episode_seeds(seed_base, vcfg.episodes_per_cell))
        )
        env.close()
        cells[cell_key(fault, severity)] = {
            "landed": stats["landed_rate"],
            "success": stats["success_rate"],
            "mean_return": stats["mean_return"],
        }
    score = sum(c["landed"] for c in cells.values()) / len(cells) if cells else clean["landed_rate"]
    return {
        "clean_success": clean["success_rate"],
        "clean_landed": clean["landed_rate"],
        "clean_return": clean["mean_return"],
        "clean": clean,
        "cells": cells,
        "robust_score": score,
        "eligible": clean["success_rate"] >= vcfg.min_clean_success,
        "clean_episodes": vcfg.clean_episodes,
        "episodes_per_cell": vcfg.episodes_per_cell,
    }


def selection_key(result: dict[str, Any]) -> tuple[int, float, float]:
    """Sort key: eligible checkpoints first by robust score, others by clean success."""
    if result["eligible"]:
        return (1, result["robust_score"], result["clean_success"])
    return (0, result["clean_success"], result["robust_score"])


def is_better(candidate: dict[str, Any], best: dict[str, Any] | None) -> bool:
    """Whether ``candidate`` should replace ``best`` (strictly better; ties keep ``best``)."""
    return best is None or selection_key(candidate) > selection_key(best)
