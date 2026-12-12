"""Record a Python episode of a memory agent behind a sensor filter, for the JS parity check.

The agent is a randomly initialised memory network (8 observations + 8 one-hot actions,
dueling) exported with ``agent_to_json``; the env has sensor noise from step 0 and the EMA
filter. For every step the trace holds the *unfiltered* (noisy) observation that entered the
filter, the network input the Python wrappers built, the Q-values and the greedy action.
``memory_parity.mjs`` replays the noisy observations through the JS EMAFilter and QAgent and
compares inputs, Q-values and actions.

Usage: python tests/web_parity/export_memory_trace.py --out trace.json [--steps 200]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lander.agents.dqn import DQNAgent
from lander.config import AgentConfig, EnvConfig, FaultConfig
from lander.envs.factory import make_env
from lander.envs.faults import find_wrapper
from lander.envs.filters import DEFAULT_FILTER_ALPHA, ObservationFilter
from lander.export.weights import agent_to_json

K = 8


def record(steps: int, alpha: float, seed: int) -> dict:
    agent = DQNAgent(
        K * 12,
        4,
        AgentConfig(hidden_sizes=[32, 32], dueling=True),
        seed=seed,
        training=False,
        obs_stack=K,
        action_history=True,
    )
    faults = FaultConfig(type="sensor_noise", severity=0.5, onset_min=0, onset_max=0)
    env = make_env(EnvConfig(obs_stack=K, action_history=True, filter_alpha=alpha, faults=faults))
    filt = find_wrapper(env, ObservationFilter)
    raw: list[list[float]] = []
    original = filt.observation

    def spy(observation: np.ndarray) -> np.ndarray:
        raw.append(np.asarray(observation, dtype=np.float64).tolist())
        return original(observation)

    filt.observation = spy
    obs, _ = env.reset(seed=seed)
    trace = []
    for _ in range(steps):
        q = agent.q_values(obs)
        action = int(np.argmax(q))
        trace.append(
            {
                "raw": raw[-1],
                "input": obs.astype(np.float64).tolist(),
                "q": q.tolist(),
                "action": action,
            }
        )
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return {
        "alpha": alpha,
        "default_alpha": DEFAULT_FILTER_ALPHA,
        "model": agent_to_json(agent),
        "steps": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=DEFAULT_FILTER_ALPHA)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    data = record(args.steps, args.alpha, args.seed)
    args.out.write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(data['steps'])} steps -> {args.out}")


if __name__ == "__main__":
    main()
