"""Round 3: fine-tune the v2 fault-aware agents from models/baseline.pt, then promote them.

Agents (3 seeds each by default):

* ``fault_aware_v2``         -- fine-tuning from the baseline, capped random faults with a
                                severity curriculum, robust checkpoint selection
                                (configs/faults/fault_aware_v2.yaml)
* ``fault_aware_v2_memory``  -- the same plus the last 8 observations and actions as input
                                (configs/faults/fault_aware_v2_memory.yaml)

The architecture flags (Double / Dueling) come from results/baseline_selection.json, so the
networks match models/baseline.pt. ``--double`` switches on Double DQN targets for a later
comparison; those runs get a ``_double`` suffix (``fault_aware_v2_double``) so they never
mix with the default runs.

Finished runs are skipped and interrupted runs resume. When every run of an agent has
finished, the seed whose selected checkpoint has the best robustness score on the *fresh*
validation seeds (``final_robust_score``, among seeds with clean success >= 95%) is copied to
models/<agent>.pt and the choice is saved to results/fault_aware_v2_selection.json.

Examples:
    python scripts/train_fault_aware_v2.py --workers 6
    python scripts/train_fault_aware_v2.py --workers 6 --quick       # 200k steps per run
    python scripts/train_fault_aware_v2.py --double --workers 6     # Double DQN comparison
    python scripts/train_fault_aware_v2.py --select-only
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
    "fault_aware_v2": "configs/faults/fault_aware_v2.yaml",
    "fault_aware_v2_memory": "configs/faults/fault_aware_v2_memory.yaml",
}
RULE = (
    "seed whose selected checkpoint has the highest robustness score (mean landed rate over the "
    "validation fault cells) on fresh validation seeds, among seeds with clean success >= the "
    "validation threshold; if none qualifies, the highest clean success"
)


def variant_name(agent: str, double: bool) -> str:
    return f"{agent}_double" if double else agent


def build_jobs(
    selection: dict,
    agents: list[str],
    seeds: list[int],
    quick: bool,
    double: bool,
    init_from: Path,
    overrides: list[str],
) -> list[Job]:
    arch = [
        f"agent.double={'true' if double else str(selection['agent']['double']).lower()}",
        f"agent.dueling={str(selection['agent']['dueling']).lower()}",
        f"train.init_from={init_from.as_posix()}",
    ]
    jobs = []
    for name in agents:
        configs = [AGENTS[name]] + (["configs/faults/quick_v2.yaml"] if quick else [])
        extra = [f"variant={variant_name(name, double)}"] if double else []
        for seed in seeds:
            jobs.append(Job(configs, [*arch, *extra, *overrides, f"seed={seed}"]))
    return jobs


def _key(run) -> tuple[int, float, float]:
    if bool(run["final_eligible"]):
        return (1, float(run["final_robust_score"]), float(run["final_clean_success"]))
    return (0, float(run["final_clean_success"]), float(run["final_robust_score"]))


def select_models(jobs: list[Job], models_dir: Path, results_dir: Path, base: dict) -> dict | None:
    """Copy the best seed of each v2 agent to ``models/`` (once all its runs have finished)."""
    cfgs = [job.resolve() for job in jobs]
    unfinished = [c.run_dir for c in cfgs if not (c.run_dir / "final_eval.json").is_file()]
    if unfinished:
        print("Not selecting models yet; unfinished runs:", *map(str, unfinished), sep="\n  ")
        return None
    final = load_final_evals(cfgs[0].run_root, cfgs[0].experiment)
    final = final[final["run_dir"].isin({str(c.run_dir) for c in cfgs})]
    out_path = results_dir / "fault_aware_v2_selection.json"
    previous = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    selection = {
        "base_variant": base["variant"],
        "init_from": cfgs[0].train.init_from,
        "selected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": RULE,
        "agents": dict(previous.get("agents", {})),
    }
    for variant, runs in final.groupby("variant"):
        best = max((r for _, r in runs.iterrows()), key=_key)
        src = Path(best["run_dir"]) / best["checkpoint"]
        dst = models_dir / f"{variant}.pt"
        copy_checkpoint(src, dst)
        selection["agents"][variant] = {
            "seed": int(best["seed"]),
            "source_checkpoint": src.as_posix(),
            "model": dst.as_posix(),
            "selected_step": best.get("best_step"),
            "final_robust_score": float(best["final_robust_score"]),
            "final_clean_success": float(best["final_clean_success"]),
            "final_eligible": bool(best["final_eligible"]),
            "seeds": [
                {
                    "seed": int(r["seed"]),
                    "best_step": r.get("best_step"),
                    "final_robust_score": float(r["final_robust_score"]),
                    "final_clean_success": float(r["final_clean_success"]),
                    "final_eligible": bool(r["final_eligible"]),
                }
                for _, r in runs.sort_values("seed").iterrows()
            ],
        }
        print(
            f"{variant}: seed {int(best['seed'])} (selected step {best.get('best_step')}, robust "
            f"score {best['final_robust_score']:.0%}, clean success "
            f"{best['final_clean_success']:.0%} on fresh validation seeds) -> {dst}"
        )
    write_json(out_path, selection)
    print(f"Saved {out_path}")
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="Merge configs/faults/quick_v2.yaml.")
    parser.add_argument("--double", action="store_true", help="Double DQN targets (_double runs).")
    parser.add_argument("--force", action="store_true", help="Restart runs from scratch.")
    parser.add_argument("--select-only", action="store_true", help="Only promote checkpoints.")
    parser.add_argument("--selection", type=Path, default=Path("results/baseline_selection.json"))
    parser.add_argument("--init-from", type=Path, default=Path("models/baseline.pt"))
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

    for path, hint in (
        (args.selection, "select_baseline.py"),
        (args.init_from, "select_baseline.py"),
    ):
        if not path.is_file():
            print(f"{path} not found. Run round 1 and scripts/{hint} first.")
            return 1
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    print(
        f"Fine-tuning {args.init_from} (variant '{selection['variant']}': "
        f"double={args.double or selection['agent']['double']}, "
        f"dueling={selection['agent']['dueling']})"
    )
    jobs = build_jobs(
        selection, args.agents, args.seeds, args.quick, args.double, args.init_from, args.overrides
    )
    load_config(jobs[0].configs, jobs[0].overrides)  # fail early on config errors
    if not args.select_only:
        run_jobs(jobs, workers=args.workers, force=args.force)
    select_models(jobs, args.models_dir, args.results_dir, selection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
