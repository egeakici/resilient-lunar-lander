"""Plot the original, resolved epsilon schedules without changing experiment files.

Run from the repository root with ``python scripts/plot_exploration_schedule.py``.
The output must not exist: this script never overwrites a figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIGS = (
    ("Baseline DQN", "configs/ablation/dqn.yaml"),
    ("Fault-aware v1", "configs/faults/fault_aware.yaml"),
    ("Fault-aware v1 + history", "configs/faults/fault_aware_history.yaml"),
    ("Fault-aware v2", "configs/faults/fault_aware_v2.yaml"),
    ("Fault-aware v2 + memory", "configs/faults/fault_aware_v2_memory.yaml"),
)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from lander.agents.schedules import epsilon_schedule
    from lander.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/figures/exploration_schedule.png"
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite an existing file: {output}")

    records = []
    schedules = []
    for name, config_path in CONFIGS:
        cfg = load_config(ROOT / config_path)
        schedule = epsilon_schedule(
            cfg.agent.eps_initial,
            cfg.agent.eps_final,
            cfg.agent.exploration_fraction,
            cfg.train.total_steps,
        )
        assert schedule(0) == cfg.agent.eps_initial
        assert schedule(schedule.duration) == cfg.agent.eps_final
        assert schedule(cfg.train.total_steps) == cfg.agent.eps_final
        schedules.append((name, cfg, schedule))
        records.append(
            {
                "name": name,
                "config": config_path,
                "initial_epsilon": cfg.agent.eps_initial,
                "final_epsilon": cfg.agent.eps_final,
                "decay_steps": schedule.duration,
                "total_steps": cfg.train.total_steps,
            }
        )

    # History and memory inherit their respective parent schedules exactly.
    for parent, child in ((1, 2), (3, 4)):
        for key in ("initial_epsilon", "final_epsilon", "decay_steps", "total_steps"):
            assert records[parent][key] == records[child][key]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    groups = (
        (0, "Baseline DQN", "#2563eb"),
        (1, "Fault-aware v1 / v1 + history", "#db6d16"),
        (3, "Fault-aware v2 / v2 + memory", "#059669"),
    )
    for index, label, color in groups:
        _, cfg, schedule = schedules[index]
        steps = np.unique(
            np.concatenate(
                (np.linspace(0, cfg.train.total_steps, 2001).astype(int),
                 [schedule.duration])
            )
        )
        values = [schedule(int(step)) for step in steps]
        for ax in axes:
            ax.plot(steps / 1000, values, color=color, linewidth=2.2, label=label)
            ax.plot(schedule.duration / 1000, schedule.end, "o", color=color, markersize=5)

    axes[0].set_xlim(0, 140)
    axes[0].set_title("Decay interval (marker = final epsilon reached)")
    axes[1].set_xlim(0, max(record["total_steps"] for record in records) / 1000)
    axes[1].set_title("Full configured training budgets")
    for ax in axes:
        ax.set_xlabel("Environment steps (thousands)")
        ax.set_ylabel("Epsilon: probability of a uniform random action")
        ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.22)
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Exploration schedules from the unchanged project configurations", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        fig.savefig(handle, format="png", dpi=180, metadata={"Software": Path(__file__).name})
    plt.close(fig)
    print(json.dumps({"output": str(output), "schedules": records}, indent=2))


if __name__ == "__main__":
    main()
