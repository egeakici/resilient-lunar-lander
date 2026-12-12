"""Pick the best ablation variant and promote its checkpoint to ``models/baseline.pt``.

Selection rule (project brief): the highest final 100-episode evaluation mean, averaged over
seeds. Variants within ``--tie-tolerance`` return points of the best are considered tied and
the tie is broken by the number of seeds that reached a mean eval return of 200, then by the
fewest environment steps to reach it. Within the chosen variant, the seed with the highest
final evaluation mean provides the checkpoint (its ``best.pt``).

Writes:
    models/baseline.pt
    results/baseline_selection.json  (read automatically by train_fault_aware.py)
    results/ablation_summary.csv, results/ablation_summary.md

Example:
    python scripts/select_baseline.py
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from lander.config import load_config
from lander.evaluation.aggregate import (
    load_final_evals,
    markdown_table,
    select_best_variant,
    summarize_variants,
)
from lander.training.trainer import copy_checkpoint
from lander.utils.jsonio import write_json

EXPECTED_VARIANTS = ("dqn", "double", "dueling", "double_dueling")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-root", type=Path, default=Path("runs"))
    parser.add_argument("--experiment", default="ablation")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tie-tolerance", type=float, default=5.0)
    args = parser.parse_args()

    final = load_final_evals(args.run_root, args.experiment)
    if final.empty:
        print(f"No finished runs in {args.run_root / args.experiment}. Run run_ablation.py first.")
        return 1
    missing = [v for v in EXPECTED_VARIANTS if v not in set(final["variant"])]
    if missing:
        print(f"Warning: no finished runs for variant(s) {missing}; selecting among the rest.")
    for variant, g in final.groupby("variant"):
        if len(g) < 3:
            print(f"Warning: variant {variant} has only {len(g)} finished seed(s).")

    summary = summarize_variants(final)
    best_variant = select_best_variant(summary, args.tie_tolerance)
    runs = final[final["variant"] == best_variant]
    best_run = runs.loc[runs["final_mean_return"].idxmax()]
    source = Path(best_run["run_dir"]) / best_run["checkpoint"]
    target = args.models_dir / "baseline.pt"
    copy_checkpoint(source, target)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.results_dir / "ablation_summary.csv", index=False)
    table = summary.rename(
        columns={
            "final_mean": "final mean return",
            "final_std": "std (seeds)",
            "final_ci95": "95% CI ±",
            "success_rate": "success rate",
            "solved_seeds": "seeds solved (≥200)",
            "steps_to_200": "steps to 200 (mean)",
            "seeds_reached_200": "seeds reaching 200",
            "wall_time_min": "wall-clock (min)",
        }
    )
    (args.results_dir / "ablation_summary.md").write_text(
        "# Ablation summary\n\n"
        "Final evaluation: 100 greedy episodes of each run's `best.pt`, averaged over seeds. "
        "'Steps to 200': first periodic evaluation (10 episodes) with mean return ≥ 200.\n\n"
        + markdown_table(table, ".2f")
        + f"\n\n**Selected baseline:** `{best_variant}` (seed {int(best_run['seed'])}).\n",
        encoding="utf-8",
    )

    run_cfg = load_config(Path(best_run["run_dir"]) / "config.yaml")
    variant_cfg = {"double": run_cfg.agent.double, "dueling": run_cfg.agent.dueling}
    selection = {
        "variant": best_variant,
        "seed": int(best_run["seed"]),
        "config": f"configs/ablation/{best_variant}.yaml",
        "agent": variant_cfg,
        "source_checkpoint": source.as_posix(),
        "model": target.as_posix(),
        "final_mean_return": float(best_run["final_mean_return"]),
        "variant_final_mean": float(summary.set_index("variant").loc[best_variant, "final_mean"]),
        "rule": (
            "highest final 100-episode eval mean averaged over seeds; ties within "
            f"{args.tie_tolerance} points broken by seeds reaching 200, then steps to 200"
        ),
        "variants": summary.to_dict(orient="records"),
        "selected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(args.results_dir / "baseline_selection.json", selection)

    print(markdown_table(summary, ".2f"))
    print(
        f"\nSelected variant: {best_variant} (seed {selection['seed']}, final mean "
        f"{selection['final_mean_return']:.1f}) -> {target}"
    )
    print(f"Saved {args.results_dir / 'baseline_selection.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
