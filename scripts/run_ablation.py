"""Round 1: train all ablation variants (DQN, Double, Dueling, Double+Dueling) x seeds.

Finished runs are skipped and interrupted runs resume, so the command can simply be
re-run after an interruption (Ctrl+C).

Examples:
    python scripts/run_ablation.py --workers 4
    python scripts/run_ablation.py --workers 1 --variants dqn --seeds 0
    python scripts/run_ablation.py --workers 4 --quick        # 200k steps per run
"""

from __future__ import annotations

import argparse

import pandas as pd

from lander.training.parallel import Job, run_jobs

VARIANTS = ("dqn", "double", "dueling", "double_dueling")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes (default 1).")
    parser.add_argument("--quick", action="store_true", help="Merge configs/quick.yaml.")
    parser.add_argument("--force", action="store_true", help="Restart runs from scratch.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override applied to every run (repeatable).",
    )
    args = parser.parse_args()

    jobs = []
    for variant in args.variants:
        configs = [f"configs/ablation/{variant}.yaml"]
        if args.quick:
            configs.append("configs/quick.yaml")
        for seed in args.seeds:
            jobs.append(Job(configs, [*args.overrides, f"seed={seed}"]))

    results = run_jobs(jobs, workers=args.workers, force=args.force)
    if results:
        df = pd.DataFrame(results)[
            [
                "variant",
                "seed",
                "final_mean_return",
                "final_success_rate",
                "steps_to_200",
                "wall_time_sec",
            ]
        ].sort_values(["variant", "seed"])
        print("\nFinal 100-episode evaluation of best.pt per run:")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
