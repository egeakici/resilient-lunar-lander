"""Round 2: train the fault-aware agents B and C, then promote their best checkpoints.

Reads results/baseline_selection.json (written by select_baseline.py) and uses the selected
variant's architecture (Double / Dueling flags) for both agents:

* B ``fault_aware``          -- RandomFaults, 8-dim observation (configs/faults/fault_aware.yaml)
* C ``fault_aware_history``  -- RandomFaults + ObservationHistory(4)
                                (configs/faults/fault_aware_history.yaml)

Finished runs are skipped and interrupted runs resume. When all runs of an agent are
finished, the seed with the highest final evaluation mean (100 episodes under RandomFaults)
is copied to models/fault_aware.pt / models/fault_aware_history.pt and the choice is saved
to results/fault_aware_selection.json.

Examples:
    python scripts/train_fault_aware.py --workers 3
    python scripts/train_fault_aware.py --workers 3 --quick      # 400k steps per run
    python scripts/train_fault_aware.py --select-only
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from lander.config import load_config
from lander.evaluation.aggregate import load_final_evals
from lander.training.parallel import Job, run_jobs
from lander.training.trainer import copy_checkpoint
from lander.utils.jsonio import write_json

AGENTS = {
    "fault_aware": "configs/faults/fault_aware.yaml",
    "fault_aware_history": "configs/faults/fault_aware_history.yaml",
}


def build_jobs(
    selection: dict, agents: list[str], seeds: list[int], quick: bool, overrides: list[str]
) -> list[Job]:
    arch = [
        f"agent.double={str(selection['agent']['double']).lower()}",
        f"agent.dueling={str(selection['agent']['dueling']).lower()}",
    ]
    jobs = []
    for name in agents:
        configs = [AGENTS[name]] + (["configs/faults/quick.yaml"] if quick else [])
        for seed in seeds:
            jobs.append(Job(configs, [*arch, *overrides, f"seed={seed}"]))
    return jobs


def select_models(
    jobs: list[Job], models_dir: Path, results_dir: Path, base_variant: str
) -> dict | None:
    """Copy the best seed of each fault-aware agent to ``models/`` (if all runs finished)."""
    cfgs = [job.resolve() for job in jobs]
    unfinished = [c.run_dir for c in cfgs if not (c.run_dir / "final_eval.json").is_file()]
    if unfinished:
        print("Not selecting models yet; unfinished runs:", *map(str, unfinished), sep="\n  ")
        return None
    run_root, experiment = cfgs[0].run_root, cfgs[0].experiment
    final = load_final_evals(run_root, experiment)
    final = final[final["run_dir"].isin({str(c.run_dir) for c in cfgs})]
    selection = {
        "base_variant": base_variant,
        "selected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "seed with the highest final 100-episode eval mean under RandomFaults",
        "agents": {},
    }
    for variant, runs in final.groupby("variant"):
        best = runs.loc[runs["final_mean_return"].idxmax()]
        src = Path(best["run_dir"]) / best["checkpoint"]
        dst = models_dir / f"{variant}.pt"
        copy_checkpoint(src, dst)
        selection["agents"][variant] = {
            "seed": int(best["seed"]),
            "source_checkpoint": src.as_posix(),
            "model": dst.as_posix(),
            "final_mean_return": float(best["final_mean_return"]),
            "seeds": runs[["seed", "final_mean_return", "final_success_rate"]].to_dict("records"),
        }
        print(
            f"{variant}: seed {int(best['seed'])} (final mean under RandomFaults "
            f"{best['final_mean_return']:.1f}) -> {dst}"
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "fault_aware_selection.json"
    write_json(out, selection)
    print(f"Saved {out}")
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="Merge configs/faults/quick.yaml.")
    parser.add_argument("--force", action="store_true", help="Restart runs from scratch.")
    parser.add_argument("--select-only", action="store_true", help="Only promote checkpoints.")
    parser.add_argument("--selection", type=Path, default=Path("results/baseline_selection.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Config override applied to every run (repeatable).",
    )
    args = parser.parse_args()

    if not args.selection.is_file():
        print(f"{args.selection} not found. Run round 1 and scripts/select_baseline.py first.")
        return 1
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    print(
        f"Base architecture from {args.selection}: variant '{selection['variant']}' "
        f"(double={selection['agent']['double']}, dueling={selection['agent']['dueling']})"
    )

    jobs = build_jobs(selection, args.agents, args.seeds, args.quick, args.overrides)
    load_config(jobs[0].configs, jobs[0].overrides)  # fail early on config errors
    if not args.select_only:
        run_jobs(jobs, workers=args.workers, force=args.force)
    select_models(jobs, args.models_dir, args.results_dir, selection["variant"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
