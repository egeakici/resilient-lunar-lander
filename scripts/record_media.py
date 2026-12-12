"""Record GIFs of agents in the showcase scenarios for the README.

Every GIF is a real, *representative* episode, chosen by a fixed rule (no cherry-picking):
the agent flies the same showcase episodes as the website replays (same fault settings, seeds
7000000, 7000001, ...; see ``lander.evaluation.showcase``), and the GIF shows the episode with
the majority outcome whose return is closest to the median of that outcome. The landed count
over all episodes, the chosen seed and the rule are logged in ``results/media/media_log.json``
and written into the GIF caption.

GIF names: ``<agent>__<scenario>.gif`` (the same names as the replay files).

A v2 agent whose promoted model is the baseline itself (selected fine-tuning step 0, see
``results/fault_aware_v2_selection.json``) gets no GIFs: they would show the baseline again.
Its old GIFs and log entries are removed.

Examples:
    python scripts/record_media.py                       # every GIF whose model exists
    python scripts/record_media.py --agent baseline --scenario dead_left_engine
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from lander.agents.registry import env_config_for, load_agent
from lander.envs.factory import make_env
from lander.evaluation.evaluate import evaluate_agent
from lander.evaluation.report import baseline_equivalent_agents
from lander.evaluation.showcase import EPISODES, SCENARIOS, representative_index, showcase_seeds
from lander.utils.jsonio import write_json
from lander.utils.plotting import label
from lander.utils.video import record_episode, save_animation

# agent -> (spec relative to --models-dir, or a baseline name; scenarios to record)
GIFS: dict[str, tuple[str, tuple[str, ...]]] = {
    "heuristic": ("heuristic", ("clean",)),
    "baseline": ("baseline.pt", ("clean", "dead_left_engine", "noise")),
    "fault_aware": ("fault_aware.pt", ("dead_left_engine", "noise")),
    "fault_aware_history": ("fault_aware_history.pt", ("dead_left_engine", "noise")),
    "fault_aware_v2": ("fault_aware_v2.pt", ("clean", "dead_left_engine", "noise")),
    "fault_aware_v2_memory": ("fault_aware_v2_memory.pt", ("clean", "dead_left_engine", "noise")),
}
RULE = (
    "representative episode: majority outcome (landed or not) over the showcase seeds, then the "
    "episode with the median return of that outcome (lower median for an even count)"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--agent", action="append", choices=list(GIFS))
    parser.add_argument("--scenario", action="append", choices=list(SCENARIOS))
    parser.add_argument("--episodes", type=int, default=EPISODES, help="Showcase episodes.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/media"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    log_path = args.out_dir / "media_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    log = {k: v for k, v in log.items() if "__" in k}  # drop entries of the old naming scheme
    equivalent = baseline_equivalent_agents(args.results_dir)
    for name in sorted(equivalent):
        for gif in sorted(args.out_dir.glob(f"{name}__*.gif")):
            gif.unlink()
            print(f"removed {gif}: promoted model of {name} = baseline")
        log = {k: v for k, v in log.items() if v.get("agent") != name}
    seeds = showcase_seeds(args.episodes)
    for name in args.agent or list(GIFS):
        if name in equivalent:
            print(f"[skip] {name}: promoted model = baseline (no improvement found)")
            continue
        spec, scenarios = GIFS[name]
        if spec.endswith(".pt"):
            path = args.models_dir / spec
            if not path.is_file():
                print(f"[skip] {name}: {path} not found")
                continue
            spec = str(path)
        for scenario in scenarios:
            if args.scenario and scenario not in args.scenario:
                continue
            scenario_label, fault = SCENARIOS[scenario]
            agent = load_agent(spec, seed=seeds[0])
            env = make_env(env_config_for(agent, fault))
            outcomes = evaluate_agent(agent, env, seeds)
            env.close()
            pick = representative_index(outcomes)
            landed = sum(bool(o["landed"]) for o in outcomes)
            caption = f"{label(name)} | {scenario_label} | lands {landed}/{len(seeds)}"
            env = make_env(env_config_for(agent, fault), render_mode="rgb_array")
            frames, record = record_episode(env, agent, seeds[pick], caption=caption)
            env.close()
            if abs(record["return"] - outcomes[pick]["return"]) > 1e-6:
                raise RuntimeError(f"{name}/{scenario}: rendered episode differs from evaluation")
            gif = f"{name}__{scenario}"
            out = save_animation(frames, args.out_dir / f"{gif}.gif")
            log[gif] = {
                "agent": name,
                "spec": Path(spec).as_posix() if spec.endswith(".pt") else spec,
                "scenario": scenario,
                "fault": dataclasses.asdict(fault),
                "seeds": [seeds[0], seeds[-1]],
                "episodes": len(seeds),
                "rule": RULE,
                **record,
                "landed_count": landed,  # over all showcase episodes ("landed": this episode)
            }
            outcome = (
                "landed" if record["landed"] else "crashed" if record["crashed"] else "timeout"
            )
            print(
                f"wrote {out}: seed {record['seed']} ({outcome}, return {record['return']:.0f}); "
                f"agent lands {landed}/{len(seeds)} showcase episodes"
            )
    write_json(log_path, log)


if __name__ == "__main__":
    main()
