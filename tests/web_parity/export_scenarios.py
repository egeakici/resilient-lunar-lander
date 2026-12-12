"""Export LunarLander scenarios for the JavaScript physics parity test.

For each scenario the Python env runs a fixed action sequence while every value drawn from
its ``np_random.uniform`` (terrain heights, initial force, engine dispersion) is recorded.
The Node script ``parity.mjs`` replays the same random values and actions through the
JavaScript port and compares the observations.

Usage:
    python tests/web_parity/export_scenarios.py --out runs/web_parity/scenarios.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic


class RecordingRNG:
    """Proxy around a NumPy Generator that records every ``uniform`` sample."""

    def __init__(self, generator: np.random.Generator) -> None:
        self.generator = generator
        self.values: list[float] = []

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
        value = self.generator.uniform(low, high, size)
        self.values.extend(float(v) for v in np.atleast_1d(value))
        return value

    def __getattr__(self, name: str) -> Any:
        return getattr(self.generator, name)


def run_scenario(seed: int, policy: str, max_steps: int) -> dict[str, Any]:
    """Run one scenario. ``policy``: ``heuristic`` (closed loop) or ``random``."""
    env = gym.make("LunarLander-v3")
    base = env.unwrapped
    rng = RecordingRNG(np.random.default_rng(seed))
    base._np_random = rng  # reset(seed=None) keeps this generator
    obs, _ = env.reset()
    action_rng = np.random.default_rng(seed + 1)
    actions, observations, rewards, terminated_flags = [], [obs.tolist()], [], []
    for _ in range(max_steps):
        if policy == "heuristic":
            action = int(heuristic(base, obs))
        else:  # sticky random actions: bursts make the trajectory more varied
            action = (
                actions[-1]
                if actions and action_rng.random() < 0.7
                else int(action_rng.integers(4))
            )
        obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        observations.append(obs.tolist())
        rewards.append(float(reward))
        terminated_flags.append(bool(terminated))
        if terminated or truncated:
            break
    env.close()
    return {
        "seed": seed,
        "policy": policy,
        "uniform_values": rng.values,
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "terminated": terminated_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("runs/web_parity/scenarios.json"))
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    scenarios = [run_scenario(s, "heuristic", args.max_steps) for s in (1, 2, 3)]
    scenarios += [run_scenario(s, "random", args.max_steps) for s in (4, 5)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scenarios": scenarios}), encoding="utf-8")
    print(f"wrote {args.out} ({len(scenarios)} scenarios)")


if __name__ == "__main__":
    main()
