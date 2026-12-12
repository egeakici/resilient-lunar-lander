"""Evaluate one or more agents for N episodes with fixed seeds and write a per-episode CSV.

Agents are ``random``, ``heuristic`` or a checkpoint path (``models/baseline.pt``).

Examples:
    python scripts/evaluate.py --agent random --agent heuristic --episodes 100 \
        --out results/baselines.csv
    python scripts/evaluate.py --agent models/baseline.pt --set env.faults.type=sensor_noise \
        --set env.faults.severity=0.5
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from lander.agents.registry import agent_label, env_config_for, load_agent
from lander.config import add_config_arguments, config_from_args
from lander.envs.factory import make_env
from lander.evaluation.aggregate import markdown_table
from lander.evaluation.evaluate import evaluate_agent, summarize
from lander.utils.seeding import episode_seeds

DEFAULT_SEED_BASE = 2_000_000  # disjoint from training (derived) and eval (1,000,000+) seeds


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agent", action="append", required=True, help="Agent spec (repeat).")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument("--out", type=Path, default=None, help="Per-episode CSV output.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Markdown summary output.")
    add_config_arguments(parser)
    args = parser.parse_args()

    cfg = config_from_args(args)
    seeds = episode_seeds(args.seed_base, args.episodes)
    frames, summaries = [], []
    for spec in args.agent:
        agent = load_agent(spec, seed=args.seed_base)
        agent_env = env_config_for(agent, cfg.env.faults)
        env_cfg = dataclasses.replace(
            cfg.env,
            obs_stack=agent_env.obs_stack,
            action_history=agent_env.action_history,
            filter_alpha=agent_env.filter_alpha
            if agent_env.filter_alpha is not None
            else cfg.env.filter_alpha,
        )
        env = make_env(env_cfg)
        records = evaluate_agent(agent, env, seeds, progress=True, desc=agent_label(spec))
        env.close()
        df = pd.DataFrame(records)
        df.insert(0, "agent", agent_label(spec))
        frames.append(df)
        stats = summarize(records)
        summaries.append({"agent": agent_label(spec), **stats})
        print(
            f"{agent_label(spec):>12}: mean {stats['mean_return']:8.1f}"
            f" +/- {stats['std_return']:6.1f}"
            f" | success {stats['success_rate']:.0%} | landed {stats['landed_rate']:.0%}"
            f" | crashed {stats['crashed_rate']:.0%}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    if args.summary_out:
        table = pd.DataFrame(summaries)
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Evaluation summary\n\n{args.episodes} episodes per agent, seeds "
            f"{args.seed_base}..{args.seed_base + args.episodes - 1}, "
            f"fault: `{cfg.env.faults.type}`.\n\n"
        )
        args.summary_out.write_text(header + markdown_table(table, ".3f") + "\n")
        print(f"wrote {args.summary_out}")


if __name__ == "__main__":
    main()
