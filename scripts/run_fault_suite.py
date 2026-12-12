"""Evaluate agents on every fault type x severity of the robustness suite.

Default agents: random, heuristic, models/baseline.pt and, if they exist,
models/fault_aware.pt and models/fault_aware_history.pt. Cells are cached in
runs/fault_suite/cells/, so an interrupted suite resumes where it stopped.

Writes results/fault_suite.csv (long format, one row per episode) and
results/fault_suite_summary.md.

Examples:
    python scripts/run_fault_suite.py --workers 4
    python scripts/run_fault_suite.py --agent heuristic --agent models/baseline.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lander.evaluation.fault_suite import SuiteConfig, cell_summary, run_suite, summary_markdown

OPTIONAL_MODELS = ("fault_aware.pt", "fault_aware_history.pt")


def default_agents(models_dir: Path) -> list[str]:
    agents = ["random", "heuristic"]
    baseline = models_dir / "baseline.pt"
    if baseline.is_file():
        agents.append(baseline.as_posix())
    else:
        print(f"Warning: {baseline} not found (run select_baseline.py); evaluating baselines only.")
    agents += [(models_dir / m).as_posix() for m in OPTIONAL_MODELS if (models_dir / m).is_file()]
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

    clean = summary[summary["severity"] == 0.0].groupby("agent", sort=False)["success_rate"].mean()
    worst = summary[summary["severity"] == 1.0].groupby("agent", sort=False)["success_rate"].mean()
    for agent in clean.index:
        print(
            f"{agent:>22}: clean success {clean[agent]:.0%}, "
            f"mean success at severity 1.0 {worst.get(agent, float('nan')):.0%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
