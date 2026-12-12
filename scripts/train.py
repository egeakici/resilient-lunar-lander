"""Train one DQN agent.

Examples:
    python scripts/train.py --config configs/ablation/dqn.yaml --seed 0
    python scripts/train.py --config configs/ablation/dqn.yaml --config configs/quick.yaml
    python scripts/train.py --config configs/ablation/dueling.yaml --set train.total_steps=5000

Re-running the same command resumes an interrupted run, or skips it if it is finished.
"""

from __future__ import annotations

import argparse
import json

from lander.config import add_config_arguments, config_from_args
from lander.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_config_arguments(parser)
    parser.add_argument("--force", action="store_true", help="Discard an existing run and restart.")
    parser.add_argument("--position", type=int, default=None, help="Progress bar line (parallel).")
    args = parser.parse_args()

    cfg = config_from_args(args)
    result = Trainer(cfg, tqdm_position=args.position, force=args.force).run()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
