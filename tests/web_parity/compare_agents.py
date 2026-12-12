"""Compare each exported agent in Python (Box2D) and in the JavaScript port (Node).

Runs N episodes per agent in both environments and writes ``docs/models/js_parity.json``.
The website reads that file: if an agent's JS success rate is clearly lower than in Python
(more than ``--max-drop`` below), its live mode is labelled "experimental" and the replay
mode becomes the default for "Watch the AI".

Usage:
    python tests/web_parity/compare_agents.py [--episodes 100] [--docs docs] [--models models]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from lander.agents.registry import load_agent
from lander.config import EnvConfig
from lander.envs.factory import make_env
from lander.evaluation.evaluate import evaluate_agent, summarize
from lander.utils.jsonio import write_json

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SEED_BASE = 2_000_000  # same seeds as results/baselines.csv


def run_js(episodes: int, docs: Path) -> dict[str, dict]:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("Node.js not found; install it to run the JS evaluation.")
    out = subprocess.run(
        [
            node,
            str(ROOT / "tests" / "web_parity" / "eval_agents.mjs"),
            "--episodes",
            str(episodes),
            "--docs",
            str(docs),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("JSON:"))
    return {r["agent"]: r for r in json.loads(line[5:])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--max-drop", type=float, default=0.10, help="Allowed success-rate drop.")
    args = parser.parse_args()

    js = run_js(args.episodes, args.docs)
    report = {}
    for name, js_stats in js.items():
        spec = "heuristic" if name == "heuristic" else str(args.models / f"{name}.pt")
        if spec != "heuristic" and not Path(spec).is_file():
            print(f"[skip] {name}: {spec} not found")
            continue
        agent = load_agent(spec)
        env = make_env(EnvConfig(obs_stack=getattr(agent, "obs_stack", 1)))
        seeds = range(PYTHON_SEED_BASE, PYTHON_SEED_BASE + args.episodes)
        py = summarize(evaluate_agent(agent, env, seeds))
        env.close()
        live_ok = js_stats["success_rate"] >= py["success_rate"] - args.max_drop
        report[name] = {
            "python": {
                k: py[k] for k in ("mean_return", "success_rate", "landed_rate", "crashed_rate")
            },
            "js": {
                k: js_stats[k]
                for k in ("mean_return", "success_rate", "landed_rate", "crashed_rate")
            },
            "episodes": args.episodes,
            "live_ok": live_ok,
        }
        print(
            f"{name:>22}: success python {py['success_rate']:.0%}"
            f" | js {js_stats['success_rate']:.0%}"
            f"  (mean return {py['mean_return']:.1f} | {js_stats['mean_return']:.1f})"
            f"  -> live mode {'OK' if live_ok else 'EXPERIMENTAL'}"
        )
    out = args.docs / "models" / "js_parity.json"
    write_json(out, report)
    print(f"wrote {out}")
    bad = [n for n, r in report.items() if not r["live_ok"]]
    if bad:
        print("WARNING: live JS agents perform clearly worse than in Python for:", ", ".join(bad))
        print("The website will label their live mode 'experimental' and default to replays.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
