"""Evaluate agents on every fault type x severity of the robustness suite.

Default agents (each only if its model exists):

* random, heuristic, models/baseline.pt
* v1: models/fault_aware.pt, models/fault_aware_history.pt
* v2: models/fault_aware_v2.pt, models/fault_aware_v2_memory.pt (and ``*_double`` if trained)
* sensor-filter entries: heuristic+filter, baseline+filter and each v2 agent +filter
  (EMA filter with the default alpha, see lander/envs/filters.py)

Cells are cached in runs/fault_suite/cells/ (keyed by a hash of the checkpoint), so an
interrupted suite resumes where it stopped and agents that are already evaluated are reused.

Writes results/fault_suite.csv (long format, one row per episode) and
results/fault_suite_summary.md (success and landed rates).

Examples:
    python scripts/run_fault_suite.py --workers 4
    python scripts/run_fault_suite.py --agent heuristic --agent models/baseline.pt+filter=0.4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lander.evaluation.fault_suite import SuiteConfig, cell_summary, run_suite, summary_markdown

V1_MODELS = ("fault_aware.pt", "fault_aware_history.pt")
V2_MODELS = (
    "fault_aware_v2.pt",
    "fault_aware_v2_memory.pt",
    "fault_aware_v2_double.pt",
    "fault_aware_v2_memory_double.pt",
)
FILTER = "+filter"


def default_agents(models_dir: Path) -> list[str]:
    agents = ["random", "heuristic", f"heuristic{FILTER}"]
    baseline = models_dir / "baseline.pt"
    if baseline.is_file():
        agents += [baseline.as_posix(), baseline.as_posix() + FILTER]
    else:
        print(f"Warning: {baseline} not found (run select_baseline.py); evaluating baselines only.")
    agents += [(models_dir / m).as_posix() for m in V1_MODELS if (models_dir / m).is_file()]
    for m in V2_MODELS:
        path = models_dir / m
        if path.is_file():
            agents += [path.as_posix(), path.as_posix() + FILTER]
    return agents


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agent", action="append", help="Agent spec (repeat). Default: see above.")
    parser.add_argument("--suite", type=Path, default=Path("configs/faults/suite.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--episodes", type=int, default=None, help="Override episodes per cell.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/fault_suite/cells"))
    parser.add_argument("--out", type=Path, default=Path("results/fault_suite.csv"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/fault_suite_summary.md"))
    args = parser.parse_args()

    suite = SuiteConfig.load(args.suite)
    if args.episodes is not None:
        suite.episodes = args.episodes
    agents = args.agent or default_agents(args.models_dir)
    print("Agents:", ", ".join(agents))

    df = run_suite(agents, suite, args.cache_dir, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = cell_summary(df)
    args.summary_out.write_text(summary_markdown(summary, suite), encoding="utf-8")
    print(f"wrote {args.out} ({len(df)} episodes) and {args.summary_out}")

    clean = summary[summary["severity"] == 0.0].groupby("agent", sort=False)
    faulty = summary[summary["severity"] > 0].groupby("agent", sort=False)
    for agent, g in clean:
        f = faulty.get_group(agent)
        print(
            f"{agent:>30}: clean success {g['success_rate'].mean():.0%} / landed "
            f"{g['landed_rate'].mean():.0%}; under faults (mean over cells) success "
            f"{f['success_rate'].mean():.0%} / landed {f['landed_rate'].mean():.0%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
