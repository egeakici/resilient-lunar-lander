"""Export trained models, replays, figures and findings to the website (docs/).

Writes:
    docs/models/<name>.json + docs/models/index.json     (Q-network weights)
    docs/replays/<agent>__<scenario>.json + index.json   (recorded episodes)
    docs/assets/figures/*.png, docs/assets/media/*.gif   (copied from results/)
    docs/assets/results.json                             (figure captions + key findings)

Only files that exist are exported; the website shows placeholders for the rest. A v2 agent
whose promoted model is the baseline itself (selected fine-tuning step 0) is not exported as a
separate agent: offering it in the agent selectors would only duplicate the baseline. Its
stale model/replay files are removed and results.json carries a note that explains why.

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
from lander.evaluation.report import NO_GAIN, baseline_equivalent_agents
from lander.export.replays import SCENARIOS, export_replays
from lander.export.weights import export_model, max_abs_difference
from lander.utils.jsonio import write_json
from lander.utils.plotting import label

MODELS = (
    "baseline",
    "fault_aware",
    "fault_aware_history",
    "fault_aware_v2",
    "fault_aware_v2_memory",
    "fault_aware_v2_double",
    "fault_aware_v2_memory_double",
)

# figure file -> (title, caption). Captions describe what is shown, not the outcome.
FIGURES = {
    "fault_aware_comparison.png": (
        "Baseline vs fault-aware",
        "Success and landed rate as faults get worse: baseline (A), v1 fault-aware agents (B, C) "
        "and the v2 fine-tuned agent (D), with 95% confidence bands.",
    ),
    "robustness_gain.png": (
        "Robustness gain",
        "Change in success and landed rate relative to the baseline, averaged over severities "
        "0.25–1.0 (hatched: with the sensor filter).",
    ),
    "clean_performance.png": (
        "The price of robustness?",
        "Success and landed rate without any fault: does robustness cost clean-task performance?",
    ),
    "fault_heatmap.png": (
        "Robustness at a glance",
        "Success rate (top) and landed rate (bottom) for every fault type and severity, per "
        "agent (100 episodes per cell).",
    ),
    "fault_aware_v2_validation.png": (
        "v2 fine-tuning",
        "Validation robustness score and clean success during v2 fine-tuning (mean ± std over "
        "seeds); checkpoints below 95% clean success are not eligible for selection.",
    ),
    "filter_effect.png": (
        "Sensor filter",
        "Landed rate with (dashed) and without (solid) the exponential-moving-average sensor "
        "filter, per fault type.",
    ),
    "ablation_learning_curves.png": (
        "Learning curves",
        "Greedy evaluation return during training for the four DQN variants (mean ± std over "
        "seeds). The dashed line marks the 'solved' threshold of 200.",
    ),
    "ablation_final_performance.png": (
        "Final performance",
        "Final 100-episode evaluation of each run's best checkpoint; dots are individual seeds.",
    ),
    "degradation_side_engine.png": ("Side-engine failure", "Success and landed rate vs severity."),
    "degradation_main_sputter.png": ("Main-engine sputter", "Success and landed rate vs severity."),
    "degradation_sensor_noise.png": ("Sensor noise", "Success and landed rate vs severity."),
    "degradation_sensor_delay.png": ("Sensor delay", "Success and landed rate vs severity."),
}


def _remove_stale(docs: Path, names: set[str]) -> None:
    """Delete exported model/replay files of agents that are no longer exported."""
    for name in sorted(names):
        stale = [docs / "models" / f"{name}.json", *(docs / "replays").glob(f"{name}__*.json")]
        for path in stale:
            if path.is_file():
                path.unlink()
                print(f"removed {path}: promoted model of {name} = baseline")


def export_models(models_dir: Path, docs: Path, skip: set[str] | None = None) -> list[dict]:
    index = []
    for name in MODELS:
        if name in (skip or set()):
            print(f"[skip] model {name}: promoted model = baseline (no improvement found)")
            continue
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
                "action_history": data["action_history"],
                "train_steps": data["train_steps"],
                "train_fault_type": data["train_fault_type"],
            }
        )
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, max |dQ| vs torch {diff:.2e})")
    write_json(docs / "models" / "index.json", index)
    return index


def export_all_replays(
    models_dir: Path, docs: Path, episodes: int, skip: set[str] | None = None
) -> list[dict]:
    index = []
    for name in MODELS:
        ckpt = models_dir / f"{name}.pt"
        if not ckpt.is_file() or name in (skip or set()):
            continue
        for scenario, (scenario_label, _) in SCENARIOS.items():  # shared with the README GIFs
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
                    "representative": data["representative"],
                }
            )
            print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, landed {landed}/{episodes})")
    write_json(docs / "replays" / "index.json", index)
    return index


def equivalence_notes(equivalent: set[str]) -> list[str]:
    """Website notes for agents left out because their promoted model is the baseline."""
    notes = []
    for name in sorted(equivalent):
        notes.append(
            f"{label(name)}: {NO_GAIN}. Robust selection kept fine-tuning step 0 (the baseline's "
            "own weights) on every seed, because no fine-tuned checkpoint kept clean success at "
            "95% or more. It is therefore not offered as a separate agent on this page."
        )
    return notes


def export_assets(results_dir: Path, docs: Path, notes: list[str] | None = None) -> None:
    figures = []
    for fname, (title, caption) in FIGURES.items():
        src = results_dir / "figures" / fname
        if src.is_file():
            dst = docs / "assets" / "figures" / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            figures.append({"file": f"assets/figures/{fname}", "title": title, "caption": caption})
    media = []
    gifs = sorted((results_dir / "media").glob("*.gif"))
    media_dir = docs / "assets" / "media"
    for gif in gifs:
        dst = media_dir / gif.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gif, dst)
        media.append(f"assets/media/{gif.name}")
    # The site mirrors results/media: drop copies of GIFs that no longer exist there
    # (e.g. the names used before the shared showcase scenarios).
    for stale in sorted(set(media_dir.glob("*.gif")) - {media_dir / g.name for g in gifs}):
        stale.unlink()
        print(f"removed stale {stale}")
    summary = results_dir / "summary.json"
    findings = (
        json.loads(summary.read_text(encoding="utf-8"))["findings"] if summary.is_file() else []
    )
    out = write_json(
        docs / "assets" / "results.json",
        {"figures": figures, "media": media, "findings": findings, "notes": notes or []},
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

    equivalent = baseline_equivalent_agents(args.results_dir)
    _remove_stale(args.docs_dir, equivalent)
    export_models(args.models_dir, args.docs_dir, skip=equivalent)
    if not args.skip_replays:
        export_all_replays(args.models_dir, args.docs_dir, args.episodes, skip=equivalent)
    export_assets(args.results_dir, args.docs_dir, equivalence_notes(equivalent))


if __name__ == "__main__":
    main()
