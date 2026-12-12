"""Record GIFs of agents (with and without faults) for the README.

Every GIF is a real episode. Fault scenarios use a fixed seed (no cherry-picking).
Scenarios marked ``pick_landing`` (the clean "landing" GIFs) try consecutive seeds until the
agent lands, at most 20; the chosen seed and the number of attempts are logged in
``media_log.json``.

Examples:
    python scripts/record_media.py                      # all scenarios whose model exists
    python scripts/record_media.py --scenario heuristic_landing
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from lander.agents.registry import load_agent
from lander.config import EnvConfig, FaultConfig
from lander.envs.factory import make_env
from lander.utils.jsonio import write_json
from lander.utils.video import record_episode, save_animation

DEAD_LEFT = FaultConfig(type="side_engine", side="left", severity=1.0, onset_min=30, onset_max=30)
HEAVY_NOISE = FaultConfig(type="sensor_noise", severity=1.0, onset_min=30, onset_max=30)

# name: (agent spec relative to --models-dir or a baseline name, fault, caption, pick_landing)
SCENARIOS: dict[str, tuple[str, FaultConfig, str, bool]] = {
    "heuristic_landing": ("heuristic", FaultConfig(), "Heuristic controller", True),
    "baseline_landing": ("baseline.pt", FaultConfig(), "Baseline DQN", True),
    "baseline_left_engine_dead": ("baseline.pt", DEAD_LEFT, "Baseline DQN", False),
    "baseline_sensor_noise": ("baseline.pt", HEAVY_NOISE, "Baseline DQN", False),
    "fault_aware_left_engine_dead": ("fault_aware.pt", DEAD_LEFT, "Fault-aware DQN", False),
    "fault_aware_sensor_noise": ("fault_aware.pt", HEAVY_NOISE, "Fault-aware DQN", False),
    "fault_aware_history_left_engine_dead": (
        "fault_aware_history.pt",
        DEAD_LEFT,
        "Fault-aware DQN + history",
        False,
    ),
    "fault_aware_history_sensor_noise": (
        "fault_aware_history.pt",
        HEAVY_NOISE,
        "Fault-aware DQN + history",
        False,
    ),
}
MAX_PICK_ATTEMPTS = 20


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/media"))
    parser.add_argument("--seed", type=int, default=5_000_000, help="Episode seed.")
    args = parser.parse_args()

    log_path = args.out_dir / "media_log.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {}
    for name in args.scenario or list(SCENARIOS):
        spec, fault, caption, pick = SCENARIOS[name]
        if spec.endswith(".pt"):
            path = args.models_dir / spec
            if not path.is_file():
                print(f"[skip] {name}: {path} not found")
                continue
            spec = str(path)
        agent = load_agent(spec, seed=args.seed)
        env_cfg = EnvConfig(obs_stack=getattr(agent, "obs_stack", 1), faults=fault)
        env = make_env(env_cfg, render_mode="rgb_array")
        attempts = MAX_PICK_ATTEMPTS if pick else 1
        for attempt in range(attempts):
            frames, record = record_episode(env, agent, args.seed + attempt, caption=caption)
            if not pick or record["landed"]:
                break
        env.close()
        out = save_animation(frames, args.out_dir / f"{name}.gif")
        log[name] = {
            "agent": spec,
            "fault": dataclasses.asdict(fault),
            "attempts": attempt + 1,
            **record,
        }
        print(
            f"wrote {out} (seed {record['seed']}, return {record['return']:.1f}, "
            f"landed={record['landed']}, crashed={record['crashed']})"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(log_path, log)


if __name__ == "__main__":
    main()
