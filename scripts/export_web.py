"""Export trained models, replays, figures and findings to the website (docs/).

Writes:
    docs/models/<name>.json + docs/models/index.json     (Q-network weights)
    docs/replays/<agent>__<scenario>.json + index.json   (recorded episodes)
    docs/assets/figures/*.png, docs/assets/media/*.gif   (copied from results/)
    docs/assets/results.json                             (figure captions + key findings)

Only files that exist are exported; the website shows placeholders for the rest.

Examples:
    python scripts/export_web.py
    python scripts/export_web.py --episodes 4 --docs-dir runs/smoke/site
        --models-dir runs/smoke/models --results-dir runs/smoke/results
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lander.agents.dqn import DQNAgent
from lander.export.replays import SCENARIOS, export_replays
from lander.export.weights import export_model, max_abs_difference
from lander.utils.jsonio import write_json
from lander.utils.plotting import label

MODELS = ("baseline", "fault_aware", "fault_aware_history")

# figure file -> (title, caption). Captions describe what is shown, not the outcome.
FIGURES = {
    "ablation_learning_curves.png": (
        "Learning curves",
        "Greedy evaluation return during training for the four DQN variants (mean ± std over "
        "seeds). The dashed line marks the 'solved' threshold of 200.",
    ),
    "ablation_final_performance.png": (
        "Final performance",
        "Final 100-episode evaluation of each run's best checkpoint; dots are individual seeds.",
    ),
    "fault_heatmap.png": (
        "Robustness at a glance",
        "Success rate for every fault type and severity, per agent (100 episodes per cell).",
    ),
    "fault_aware_comparison.png": (
        "Baseline vs fault-aware",
        "Success rate as faults get worse, for the baseline (A), fault-aware (B) and "
        "fault-aware + history (C) agents, with 95% confidence bands.",
    ),
    "robustness_gain.png": (
        "Robustness gain",
        "Change in success rate relative to the baseline, averaged over severities 0.25–1.0.",
    ),
    "clean_performance.png": (
        "The price of robustness?",
        "Success rate without any fault: does training with faults cost clean-task performance?",
    ),
    "degradation_side_engine.png": ("Side-engine failure", "Success rate vs severity."),
    "degradation_main_sputter.png": ("Main-engine sputter", "Success rate vs severity."),
    "degradation_sensor_noise.png": ("Sensor noise", "Success rate vs severity."),
    "degradation_sensor_delay.png": ("Sensor delay", "Success rate vs severity."),
}


def export_models(models_dir: Path, docs: Path) -> list[dict]:
    index = []
    for name in MODELS:
        ckpt = models_dir / f"{name}.pt"
        if not ckpt.is_file():
            print(f"[skip] model {name}: {ckpt} not found")
            continue
        out = docs / "models" / f"{name}.json"
        data = export_model(ckpt, out)
        diff = max_abs_difference(DQNAgent.load(ckpt), data)
        index.append(
            {
                "name": name,
                "label": label(name),
                "file": f"models/{name}.json",
                "arch": data["arch"],
                "double": data["double"],
                "obs_stack": data["obs_stack"],
                "train_steps": data["train_steps"],
                "train_fault_type": data["train_fault_type"],
            }
        )
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, max |dQ| vs torch {diff:.2e})")
    write_json(docs / "models" / "index.json", index)
    return index


def export_all_replays(models_dir: Path, docs: Path, episodes: int) -> list[dict]:
    index = []
    for name in MODELS:
        ckpt = models_dir / f"{name}.pt"
        if not ckpt.is_file():
            continue
        for scenario, (scenario_label, _) in SCENARIOS.items():
            out = docs / "replays" / f"{name}__{scenario}.json"
            data = export_replays(ckpt, name, scenario, out, episodes=episodes)
            landed = sum(e["outcome"]["landed"] for e in data["episodes"])
            index.append(
                {
                    "agent": name,
                    "scenario": scenario,
                    "label": scenario_label,
                    "file": f"replays/{out.name}",
                    "episodes": len(data["episodes"]),
                    "landed": landed,
                }
            )
            print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, landed {landed}/{episodes})")
    write_json(docs / "replays" / "index.json", index)
    return index


def export_assets(results_dir: Path, docs: Path) -> None:
    figures = []
    for fname, (title, caption) in FIGURES.items():
        src = results_dir / "figures" / fname
        if src.is_file():
            dst = docs / "assets" / "figures" / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            figures.append({"file": f"assets/figures/{fname}", "title": title, "caption": caption})
    media = []
    for gif in sorted((results_dir / "media").glob("*.gif")):
        dst = docs / "assets" / "media" / gif.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gif, dst)
        media.append(f"assets/media/{gif.name}")
    summary = results_dir / "summary.json"
    findings = (
        json.loads(summary.read_text(encoding="utf-8"))["findings"] if summary.is_file() else []
    )
    out = write_json(
        docs / "assets" / "results.json", {"figures": figures, "media": media, "findings": findings}
    )
    print(f"wrote {out} ({len(figures)} figures, {len(media)} GIFs, {len(findings)} findings)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--episodes", type=int, default=10, help="Replays per agent and scenario.")
    parser.add_argument("--skip-replays", action="store_true")
    args = parser.parse_args()

    export_models(args.models_dir, args.docs_dir)
    if not args.skip_replays:
        export_all_replays(args.models_dir, args.docs_dir, args.episodes)
    export_assets(args.results_dir, args.docs_dir)


if __name__ == "__main__":
    main()
