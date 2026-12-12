"""Fine-tuning stability diagnostics for the v2 agents (short single-seed runs).

Fine-tuning models/baseline.pt with the settings used to train it from scratch made the policy
collapse (it learned to hover until the time limit). This script reruns the small grid of
settings that was used to find stable ones and writes a report from the runs' own files:

* every run: seed 0, 80k steps (one run 40k), validation every 10k steps on 20 clean episodes
  and 10 episodes per fault cell (the full v2 runs: 400k steps, 50 clean episodes, 30 per cell);
* each row of the report is read from the run's ``config.yaml`` (the settings actually used)
  and ``eval.csv`` (the validation results), never typed in by hand.

The runs go to runs/diag_v2/<name>/ (smoke-size artifacts; nothing is written to models/).
Finished runs are skipped, so ``--report-only`` and reruns are cheap.

Examples:
    python scripts/diagnose_finetune.py --workers 5            # run missing runs + report
    python scripts/diagnose_finetune.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from lander.training.parallel import Job, run_jobs

V2 = "configs/faults/fault_aware_v2.yaml"
MEMORY = "configs/faults/fault_aware_v2_memory.yaml"
COMMON = [
    "seed=0",
    "train.total_steps=80000",
    "train.eval_every=10000",
    "train.validation.clean_episodes=20",
    "train.validation.episodes_per_cell=10",
    "train.final_eval_episodes=10",
    "train.progress_bar=false",
]


def _agent(lr: float, target: int, tau: float = 1.0, input_scale: float = 1.0) -> list[str]:
    return [
        f"agent.learning_rate={lr}",
        f"agent.target_update_interval={target}",
        f"agent.tau={tau}",
        f"agent.input_lr_scale={input_scale}",
    ]


# name -> (config, overrides, question the run answers)
GRID: dict[str, tuple[str, list[str], str]] = {
    "lr1e-4": (V2, _agent(1e-4, 1000), "baseline's own settings"),
    "lr1e-4_40k": (
        V2,
        [*_agent(1e-4, 1000), "train.total_steps=40000"],
        "same in 40k steps (faster epsilon decay and curriculum)",
    ),
    "lr1e-4_soft": (V2, _agent(1e-4, 1000, tau=0.005), "soft target updates"),
    "lr3e-5": (V2, _agent(3e-5, 1000), "smaller learning rate"),
    "lr1e-5": (V2, _agent(1e-5, 1000), "even smaller learning rate"),
    "lr3e-5_t4k": (V2, _agent(3e-5, 4000), "plus slower target updates (v2 setting)"),
    "memory_lr3e-5_t4k": (
        MEMORY,
        ["env.action_history=true", *_agent(3e-5, 4000)],
        "v2 setting on the 96-input network",
    ),
    "memory_inlr": (
        MEMORY,
        ["env.action_history=true", *_agent(3e-5, 4000, input_scale=0.125)],
        "input-layer learning rate x 1/8",
    ),
    "mem_in32": (
        MEMORY,
        ["env.action_history=true", *_agent(3e-5, 4000, input_scale=0.03125)],
        "input-layer learning rate x 1/32",
    ),
    "mem_noact": (
        MEMORY,
        ["env.action_history=false", *_agent(3e-5, 4000, input_scale=0.125)],
        "observations only (are the actions the problem?)",
    ),
    "mem_lr1e-5": (
        MEMORY,
        ["env.action_history=true", *_agent(1e-5, 4000, input_scale=0.125)],
        "smaller learning rate (v2 memory setting)",
    ),
}


def build_jobs(root: Path, init_from: Path, selection: dict) -> dict[str, Job]:
    arch = [
        f"agent.double={str(selection['agent']['double']).lower()}",
        f"agent.dueling={str(selection['agent']['dueling']).lower()}",
        f"train.init_from={init_from.as_posix()}",
    ]
    return {
        name: Job([config], [*COMMON, *arch, *overrides, f"run_root={(root / name).as_posix()}"])
        for name, (config, overrides, _) in GRID.items()
    }


def _fmt_rates(values: pd.Series) -> str:
    return " ".join(f"{v:.0%}".rjust(4) for v in values)


def run_summary(run_dir: Path) -> dict | None:
    eval_csv, config_yaml = run_dir / "eval.csv", run_dir / "config.yaml"
    if not (eval_csv.is_file() and config_yaml.is_file()):
        return None
    cfg = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    df = pd.read_csv(eval_csv).sort_values("step")
    later = df[df["step"] > 0]
    agent, env = cfg["agent"], cfg["env"]
    inputs = 8 * env["obs_stack"] + (4 * env["obs_stack"] if env.get("action_history") else 0)
    eligible = df[df["eligible"].astype(bool)]
    return {
        "inputs": inputs,
        "lr": agent["learning_rate"],
        "target": agent["target_update_interval"],
        "tau": agent["tau"],
        "input_scale": agent.get("input_lr_scale", 1.0),
        "steps": " ".join(f"{int(s) // 1000}k".rjust(4) for s in df["step"]),
        "clean": _fmt_rates(df["success_rate"]),
        "robust": _fmt_rates(df["robust_score"]),
        "min_clean": later["success_rate"].min(),
        "below": int((later["success_rate"] < 0.95).sum()),
        "n_later": len(later),
        "best_eligible": eligible["robust_score"].max() if len(eligible) else float("nan"),
        "start_robust": float(df["robust_score"].iloc[0]),
    }


def report(jobs: dict[str, Job]) -> str:
    rows, curves = [], []
    for name, job in jobs.items():
        s = run_summary(job.resolve().run_dir)
        question = GRID[name][2]
        if s is None:
            rows.append(f"| `{name}` | {question} | not run | | | | | | |")
            continue
        rows.append(
            f"| `{name}` | {question} | {s['inputs']} | {s['lr']:g} | {s['target']} | "
            f"{s['tau']:g} | {s['input_scale']:g} | {s['min_clean']:.0%} | "
            f"{s['below']}/{s['n_later']} |"
        )
        curves.append(
            f"`{name}`\n\n```\nstep          {s['steps']}\n"
            f"clean succ.   {s['clean']}\nrobust score  {s['robust']}\n```"
        )
    return "\n".join(
        [
            "# Fine-tuning stability diagnostics (v2)",
            "",
            "Made by `python scripts/diagnose_finetune.py` from the runs in `runs/diag_v2/`. "
            "These are **short single-seed diagnostics** (80k steps unless noted, validation on "
            "20 clean episodes and 10 episodes per fault cell every 10k steps), used only to "
            "choose stable fine-tuning settings; they are not results. Clean success on 20 "
            "episodes has a wide confidence interval (one failure = 5 points).",
            "",
            "Step 0 is `models/baseline.pt` itself, so every run starts from the same numbers.",
            "",
            "| run | question | inputs | lr | target interval | tau | input-layer lr scale | "
            "min clean success (after step 0) | evals below 95% clean |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
            "",
            "## Validation curves",
            "",
            "Clean success and robustness score (mean landed rate over the validation fault "
            "cells) at each validation point.",
            "",
            *[c + "\n" for c in curves],
            "## What was chosen and why",
            "",
            "- **fault_aware_v2** uses `lr3e-5_t4k`: it had the fewest evaluations below 95% "
            "clean success of the 8-input runs. With the baseline's own learning rate the "
            "policy lost the clean task: gradually in `lr1e-4` and abruptly in `lr1e-4_40k` "
            "(same settings, only the schedule is twice as fast), where it learned to hover "
            "until the time limit.",
            "- **fault_aware_v2_memory** uses `mem_lr1e-5`: with the v2 setting the 96-input "
            "network collapsed; scaling the input layer's learning rate alone was not enough, "
            "and dropping the action one-hots (`mem_noact`) did not remove the dips either, so "
            "the actions are not the only cause. With lr 1e-5 (input layer x 1/8) the dips "
            "were early and clean success stayed at 100% for the rest of the run. This is one "
            "seed over 80k steps: the full 400k-step runs may still drift, which is why the "
            "robust checkpoint selection below matters most for this agent.",
            "- Whatever happens in a full run, robust checkpoint selection keeps the best "
            "eligible checkpoint, and step 0 (the baseline itself) is always a candidate, so "
            "a collapse late in training cannot make the selected model worse than the "
            "baseline on the validation set.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", nargs="+", choices=list(GRID), default=list(GRID))
    parser.add_argument("--root", type=Path, default=Path("runs/diag_v2"))
    parser.add_argument("--init-from", type=Path, default=Path("models/baseline.pt"))
    parser.add_argument("--selection", type=Path, default=Path("results/baseline_selection.json"))
    parser.add_argument("--report", type=Path, default=Path("configs/faults/finetune_stability.md"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    for path in (args.selection, args.init_from):
        if not path.is_file():
            print(f"{path} not found. Run round 1 and scripts/select_baseline.py first.")
            return 1
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    jobs = build_jobs(args.root, args.init_from, selection)
    if not args.report_only:
        run_jobs([jobs[name] for name in args.runs], workers=args.workers)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report(jobs), encoding="utf-8")
    print(f"Saved {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
