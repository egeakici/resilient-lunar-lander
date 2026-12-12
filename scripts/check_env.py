"""Verify the installation: create LunarLander-v3 and run one random episode.

Usage:
    python scripts/check_env.py [--seed 0] [--env-id LunarLander-v3]
"""

from __future__ import annotations

import argparse
import platform
import sys


def main() -> int:
    """Run one random episode and print a short report. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="Episode seed (default: 0).")
    parser.add_argument("--env-id", default="LunarLander-v3", help="Gymnasium environment id.")
    args = parser.parse_args()

    try:
        import gymnasium as gym
        import torch
    except ImportError as exc:
        print(f"Import failed: {exc}. Did you activate the virtual environment?")
        return 1

    print(f"Python     {platform.python_version()} ({platform.system()})")
    print(f"Gymnasium  {gym.__version__}")
    print(f"PyTorch    {torch.__version__} (CUDA available: {torch.cuda.is_available()})")

    try:
        env = gym.make(args.env_id)
    except Exception as exc:  # report any Box2D/import failure clearly
        print(f"Could not create {args.env_id}: {exc}")
        print(
            "Box2D is probably missing: run `pip install swig`, "
            'then `pip install "gymnasium[box2d]"`.'
        )
        return 1

    obs, _ = env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    total, steps, terminated, truncated = 0.0, 0, False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        total += float(reward)
        steps += 1
    env.close()

    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    print(
        f"Random episode: {steps} steps, return {total:.1f}, "
        f"terminated={terminated}, truncated={truncated}"
    )
    print("OK: LunarLander runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
