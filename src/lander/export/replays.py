"""Record episodes as compact JSON replays for the website's replay mode.

One file holds several episodes of one agent in one scenario::

    {"format": 1, "agent": "baseline", "scenario": "clean", "label": "...",
     "fault": {...FaultConfig...}, "frame_step": 2, "columns": [...],
     "episodes": [{"seed": ..., "terrain": {...}, "frames": [[...], ...],
                   "fault_onset": ..., "fault_side": ..., "outcome": {...}}]}

Each frame is a flat list (see ``COLUMNS``): lander and leg poses in Box2D world units
(x right, y up, origin bottom-left, viewport 20 x 13.33), the commanded and executed action,
a bit field and the four Q-values. Engine bits are OR-ed over the skipped frames so short
engine pulses stay visible.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from lander.agents.dqn import DQNAgent
from lander.config import EnvConfig, FaultConfig
from lander.envs.factory import make_env

COLUMNS = [
    "x",
    "y",
    "angle",
    "leg0_x",
    "leg0_y",
    "leg0_angle",
    "leg1_x",
    "leg1_y",
    "leg1_angle",
    "action",
    "executed",
    "flags",
    "q0",
    "q1",
    "q2",
    "q3",
]
FLAG_MAIN, FLAG_LEFT, FLAG_RIGHT, FLAG_LEG0, FLAG_LEG1, FLAG_FAULT = 1, 2, 4, 8, 16, 32
ENGINE_FLAGS = {1: FLAG_LEFT, 2: FLAG_MAIN, 3: FLAG_RIGHT}

SCENARIOS: dict[str, tuple[str, FaultConfig]] = {
    "clean": ("No faults", FaultConfig()),
    "dead_left_engine": (
        "Left engine dies mid-flight",
        FaultConfig(type="side_engine", side="left", severity=1.0),
    ),
    "sputter": ("Main engine sputters (p = 0.6)", FaultConfig(type="main_sputter", severity=0.75)),
    "noise": (
        "Heavy sensor noise (sigma = 0.375)",
        FaultConfig(type="sensor_noise", severity=0.75),
    ),
}


def terrain_of(env: Any) -> dict[str, Any]:
    """Terrain polyline and helipad of the current episode (world units)."""
    base = env.unwrapped
    xs = [p[0][0] for p in base.sky_polys] + [base.sky_polys[-1][1][0]]
    ys = [p[0][1] for p in base.sky_polys] + [base.sky_polys[-1][1][1]]
    return {
        "x": [round(v, 4) for v in xs],
        "y": [round(v, 4) for v in ys],
        "helipad_x1": round(base.helipad_x1, 4),
        "helipad_x2": round(base.helipad_x2, 4),
        "helipad_y": round(base.helipad_y, 4),
    }


def _pose(env: Any) -> list[float]:
    base = env.unwrapped
    out = []
    for body in (base.lander, *base.legs):
        out += [round(body.position.x, 3), round(body.position.y, 3), round(body.angle, 3)]
    return out


def record_replay_episode(env: Any, agent: DQNAgent, seed: int, frame_step: int = 2) -> dict:
    """Run one greedy episode and return its compact replay record."""
    agent.reset()
    obs, info = env.reset(seed=seed)
    terrain = terrain_of(env)
    frames: list[list[float]] = []
    pending_flags = 0
    step = 0

    def frame(action: int, executed: int, flags: int, q: np.ndarray) -> list[float]:
        return [*_pose(env), action, executed, flags, *[round(float(v), 2) for v in q]]

    q = agent.q_values(obs)
    frames.append(frame(int(np.argmax(q)), 0, 0, q))
    while True:
        q = agent.q_values(obs)
        action = int(np.argmax(q))
        obs, _, terminated, truncated, info = env.step(action)
        step += 1
        executed = int(info["executed_action"])
        pending_flags |= ENGINE_FLAGS.get(executed, 0)
        done = terminated or truncated
        if step % frame_step == 0 or done:
            legs = env.unwrapped.legs
            flags = pending_flags
            flags |= FLAG_LEG0 if legs[0].ground_contact else 0
            flags |= FLAG_LEG1 if legs[1].ground_contact else 0
            flags |= FLAG_FAULT if info.get("fault_active") else 0
            frames.append(frame(action, executed, flags, q))
            pending_flags = 0
        if done:
            break
    ep = info["episode"]
    return {
        "seed": seed,
        "terrain": terrain,
        "frames": frames,
        "fault_onset": info.get("fault_onset"),
        "fault_side": info.get("fault_side"),
        "outcome": {
            "return": round(ep["return"], 2),
            "length": ep["length"],
            "landed": ep["landed"],
            "crashed": ep["crashed"],
            "success": ep["success"],
            "main_engine_frames": ep["main_engine_frames"],
            "side_engine_frames": ep["side_engine_frames"],
        },
    }


def export_replays(
    checkpoint: str | Path,
    agent_name: str,
    scenario: str,
    out_path: str | Path,
    episodes: int = 10,
    seed_base: int = 7_000_000,
    frame_step: int = 2,
) -> dict[str, Any]:
    """Record ``episodes`` replays of one agent in one scenario and write them as JSON."""
    label, fault = SCENARIOS[scenario]
    agent = DQNAgent.load(checkpoint)
    env = make_env(EnvConfig(obs_stack=agent.obs_stack, faults=fault))
    data = {
        "format": 1,
        "agent": agent_name,
        "scenario": scenario,
        "label": label,
        "fault": dataclasses.asdict(fault),
        "frame_step": frame_step,
        "fps": 50,
        "columns": COLUMNS,
        "episodes": [
            record_replay_episode(env, agent, seed_base + i, frame_step) for i in range(episodes)
        ],
    }
    env.close()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return data
