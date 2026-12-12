"""Regenerate every figure and the results summary from saved logs.

Figures whose inputs do not exist yet are skipped with a message, so this can be run after
any stage of the pipeline.

Inputs:  runs/ablation/**, runs/fault_aware/**, results/fault_suite.csv, results/*.json|csv
Outputs: results/figures/*.png, results/summary.md, results/summary.json

Example:
    python scripts/make_plots.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lander.evaluation import figures
from lander.evaluation.aggregate import load_eval_curves, load_final_evals
from lander.evaluation.fault_suite import cell_summary
from lander.evaluation.report import build_summary
from lander.utils.jsonio import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--smooth", type=int, default=3, help="Rolling window (evaluations).")
    args = parser.parse_args()
    out = args.results_dir / "figures"
    written: list[Path] = []

    def skip(what: str, why: str) -> None:
        print(f"[skip] {what}: {why}")

    # Round 1: ablation
    curves = load_eval_curves(args.run_root, "ablation")
    if curves.empty:
        skip("ablation figures", f"no eval.csv files under {args.run_root / 'ablation'}")
    else:
        written.append(
            figures.learning_curves(
                curves,
                out / "ablation_learning_curves.png",
                "DQN ablation: learning curves",
                args.smooth,
            )
        )
        final = load_final_evals(args.run_root, "ablation")
        if not final.empty:
            written.append(
                figures.final_performance_bars(
                    final, out / "ablation_final_performance.png", "DQN ablation: final performance"
                )
            )

    # Round 2: fault-aware training curves
    fa_curves = load_eval_curves(args.run_root, "fault_aware")
    if fa_curves.empty:
        skip("fault-aware learning curves", "no runs under runs/fault_aware")
    else:
        written.append(
            figures.learning_curves(
                fa_curves,
                out / "fault_aware_learning_curves.png",
                "Fault-aware training (evaluated under random faults)",
                args.smooth,
            )
        )

    # Fault suite
    suite_csv = args.results_dir / "fault_suite.csv"
    if not suite_csv.is_file():
        skip("fault-suite figures", f"{suite_csv} not found")
    else:
        summary = cell_summary(pd.read_csv(suite_csv))
        summary.to_csv(args.results_dir / "fault_suite_cells.csv", index=False)
        for fault in dict.fromkeys(summary["fault"]):
            written.append(figures.degradation(summary, fault, out / f"degradation_{fault}.png"))
        written.append(figures.heatmaps(summary, out / "fault_heatmap.png"))
        agents = set(summary["agent"])
        if {"baseline", "fault_aware", "fault_aware_history"} <= agents:
            written.append(
                figures.fault_aware_comparison(summary, out / "fault_aware_comparison.png")
            )
            written.append(figures.robustness_gain(summary, out / "robustness_gain.png"))
        else:
            skip("fault-aware comparison", "fault-aware agents not in the fault suite yet")
        written.append(figures.clean_performance(summary, out / "clean_performance.png"))

    md, data = build_summary(args.results_dir)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "summary.md").write_text(md, encoding="utf-8")
    write_json(args.results_dir / "summary.json", data)
    for path in written:
        print(f"wrote {path}")
    print(f"wrote {args.results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
