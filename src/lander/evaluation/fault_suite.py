"""Robustness suite: agents x fault types x severities on a fixed list of episode seeds.

Each (agent, fault, severity) cell is cached as a CSV keyed by a hash of the agent's
checkpoint, so an interrupted suite resumes and a retrained model is re-evaluated.
"""

from __future__ import annotations

import dataclasses
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from tqdm import tqdm

from lander.agents.registry import agent_label, env_config_for, load_agent, parse_spec
from lander.config import FAULT_TYPES, FaultConfig, from_dict
from lander.envs.factory import make_env
from lander.evaluation.aggregate import markdown_table, wilson_interval
from lander.evaluation.evaluate import evaluate_agent
from lander.utils.seeding import episode_seeds

COLUMNS = [
    "agent",
    "fault",
    "severity",
    "seed",
    "episode",
    "return",
    "success",
    "landed",
    "crashed",
    "truncated",
    "length",
    "main_engine_frames",
    "side_engine_frames",
    "fault_onset",
    "fault_side",
]


@dataclass
class SuiteConfig:
    """Fault suite definition (``configs/faults/suite.yaml``)."""

    episodes: int = 100
    seed_base: int = 3_000_000
    severities: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    faults: list[str] = field(default_factory=lambda: list(FAULT_TYPES))
    fault_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> SuiteConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cfg = from_dict(cls, data)
        unknown = set(cfg.faults) - set(FAULT_TYPES)
        if unknown:
            raise ValueError(f"unknown fault types in suite: {sorted(unknown)}")
        return cfg

    def fault_config(self, fault: str, severity: float) -> FaultConfig:
        return from_dict(FaultConfig, {**self.fault_params, "type": fault, "severity": severity})


def agent_fingerprint(spec: str) -> str:
    """Short content hash of a checkpoint (``random``/``heuristic`` map to themselves).

    A sensor filter adds its alpha (``<hash>-f0.5``), so filtered and unfiltered cells of
    the same network are cached separately.
    """
    base, alpha = parse_spec(spec)
    path = Path(base)
    tag = base if not path.is_file() else hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    return tag if alpha is None else f"{tag}-f{alpha:g}"


def run_cell(spec: str, fault: str, severity: float, suite: SuiteConfig) -> pd.DataFrame:
    """Evaluate one agent on one (fault, severity) cell."""
    torch.set_num_threads(1)
    agent = load_agent(spec, seed=suite.seed_base)
    env = make_env(env_config_for(agent, suite.fault_config(fault, severity)))
    seeds = episode_seeds(suite.seed_base, suite.episodes)
    records = evaluate_agent(agent, env, seeds)
    env.close()
    df = pd.DataFrame(records)
    df["agent"] = agent_label(spec)
    df["fault"] = fault
    df["severity"] = severity
    df["episode"] = range(len(df))
    for col in ("fault_onset", "fault_side"):
        if col not in df:
            df[col] = ""
    return df[COLUMNS]


def _cell_path(cache_dir: Path, spec: str, fault: str, severity: float, episodes: int) -> Path:
    name = f"{agent_label(spec)}-{agent_fingerprint(spec)}__{fault}__{severity:.2f}__{episodes}.csv"
    return cache_dir / name


def _run_and_cache(spec: str, fault: str, severity: float, suite: SuiteConfig, path: Path) -> str:
    df = run_cell(spec, fault, severity, suite)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return str(path)


def run_suite(
    agents: list[str], suite: SuiteConfig, cache_dir: Path, workers: int = 1
) -> pd.DataFrame:
    """Run (or load from cache) every cell and return the long-format results."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cells = [
        (spec, fault, float(sev), _cell_path(cache_dir, spec, fault, float(sev), suite.episodes))
        for spec in agents
        for fault in suite.faults
        for sev in suite.severities
    ]
    todo = [c for c in cells if not c[3].is_file()]
    print(
        f"{len(cells)} cells: {len(cells) - len(todo)} cached, {len(todo)} to evaluate "
        f"({suite.episodes} episodes each, {workers} worker(s))"
    )
    bar = tqdm(total=len(todo), desc="fault suite", unit="cell", dynamic_ncols=True)
    if workers <= 1:
        for spec, fault, sev, path in todo:
            bar.set_postfix_str(f"{agent_label(spec)} {fault} {sev:.2f}")
            _run_and_cache(spec, fault, sev, suite, path)
            bar.update()
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [pool.submit(_run_and_cache, s, f, v, suite, p) for s, f, v, p in todo]
            for future in as_completed(futures):
                future.result()
                bar.update()
    bar.close()
    return pd.concat([pd.read_csv(c[3]) for c in cells], ignore_index=True)


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per (agent, fault, severity): mean return, rates, Wilson CIs for success and landed."""
    rows = []
    for (agent, fault, sev), g in df.groupby(["agent", "fault", "severity"], sort=False):
        n = len(g)
        succ = int(g["success"].astype(bool).sum())
        landed = int(g["landed"].astype(bool).sum())
        lo, hi = wilson_interval(succ, n)
        landed_lo, landed_hi = wilson_interval(landed, n)
        rows.append(
            {
                "agent": agent,
                "fault": fault,
                "severity": float(sev),
                "episodes": n,
                "mean_return": float(g["return"].mean()),
                "std_return": float(g["return"].std(ddof=0)),
                "success_rate": succ / n,
                "success_lo": lo,
                "success_hi": hi,
                "landed_rate": landed / n,
                "landed_lo": landed_lo,
                "landed_hi": landed_hi,
                "crashed_rate": float(g["crashed"].astype(bool).mean()),
                "mean_main_engine_frames": float(g["main_engine_frames"].mean()),
                "mean_side_engine_frames": float(g["side_engine_frames"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summary_markdown(summary: pd.DataFrame, suite: SuiteConfig) -> str:
    """Markdown tables: success rate and mean return per agent x severity, one block per fault."""
    parts = [
        "# Fault suite summary\n",
        f"{suite.episodes} episodes per cell on seeds {suite.seed_base}.."
        f"{suite.seed_base + suite.episodes - 1}; fault onset sampled from "
        f"[{suite.fault_params.get('onset_min', 0)}, {suite.fault_params.get('onset_max', 150)}]."
        " Success = episode return ≥ 200; landed = came to rest without crashing."
        " Generated by `scripts/run_fault_suite.py`.\n",
    ]
    for fault in suite.faults:
        sub = summary[summary["fault"] == fault]
        if sub.empty:
            continue
        for metric, title, fmt in (
            ("success_rate", "success rate (return ≥ 200)", ".2f"),
            ("landed_rate", "landed rate (came to rest without crashing)", ".2f"),
            ("mean_return", "mean return", ".1f"),
        ):
            pivot = sub.pivot_table(index="agent", columns="severity", values=metric, sort=False)
            pivot.columns = [f"sev {c:.2f}" for c in pivot.columns]
            parts.append(f"\n## {fault}: {title}\n")
            parts.append(markdown_table(pivot.reset_index(), fmt))
    return "\n".join(parts) + "\n"


def suite_to_dict(suite: SuiteConfig) -> dict[str, Any]:
    return dataclasses.asdict(suite)
