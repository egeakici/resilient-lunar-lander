"""Physics parity between the Python env and the JavaScript port (requires Node.js)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _node(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [NODE, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600
    )


def test_physics_parity(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/web_parity/export_scenarios.py"),
            "--out",
            str(scenarios),
        ],
        check=True,
        capture_output=True,
    )
    result = _node("tests/web_parity/parity.mjs", str(scenarios), "--steps", "100")
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(next(ln for ln in result.stdout.splitlines() if ln.startswith("JSON:"))[5:])
    assert all(r["ok"] for r in report)
    assert all(r["steps"] >= 50 for r in report)


def test_js_heuristic_matches_python_statistically() -> None:
    """Whole episodes: the heuristic lands about as often in JS as in Python (~88-91%)."""
    result = _node("tests/web_parity/eval_agents.mjs", "--episodes", "300", "--agents", "heuristic")
    assert result.returncode == 0, result.stderr
    stats = json.loads(next(ln for ln in result.stdout.splitlines() if ln.startswith("JSON:"))[5:])[
        0
    ]
    assert stats["landed_rate"] == pytest.approx(0.91, abs=0.07)
    assert stats["mean_return"] == pytest.approx(236, abs=25)


def test_js_modules_load_and_faults_work() -> None:
    script = """
    import { importDocs } from "./tests/web_parity/load_env.mjs";
    const { FaultController } = await importDocs("env/faults.js");
    const { LunarLander } = await importDocs("env/lunarLander.js");
    const f = new FaultController(1);
    f.set({ leftEngine: 1 });
    const blocked = [...Array(50)].every(() => f.applyAction(1) === 0) && f.applyAction(3) === 3;
    f.set({ leftEngine: 0, delay: 0.3 });
    const env = new LunarLander();
    let { obs } = env.reset(7);
    const truth = [obs]; const seen = [f.reset(obs)];
    for (let t = 0; t < 10; t++) {
      obs = env.step(0).obs; truth.push(obs); seen.push(f.observe(obs));
    }
    const delayed = seen.every((o, t) => o.every((v, i) => v === truth[Math.max(t - 3, 0)][i]));
    const a = new LunarLander(); const b = new LunarLander();
    const same = JSON.stringify(a.reset(3).obs) === JSON.stringify(b.reset(3).obs);
    console.log(JSON.stringify({ blocked, delayed, same }));
    """
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "blocked": True,
        "delayed": True,
        "same": True,
    }


def test_js_memory_agent_and_filter_match_python(tmp_path: Path) -> None:
    """Memory input (8 obs + 8 one-hot actions) behind the EMA filter: same inputs, Q, actions."""
    trace = tmp_path / "trace.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/web_parity/export_memory_trace.py"),
            "--out",
            str(trace),
        ],
        check=True,
        capture_output=True,
    )
    result = _node("tests/web_parity/memory_parity.mjs", str(trace))
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(next(ln for ln in result.stdout.splitlines() if ln.startswith("JSON:"))[5:])
    assert report["steps"] >= 50 and report["inputLength"]
    assert report["maxInputDiff"] < 1e-5  # float32 (Python) vs float64 (JS) filter state
    assert report["maxQDiff"] < 1e-3  # exported weights are rounded to 6 significant digits
    assert report["actionMismatches"] == 0
    assert report["jsDefaultAlpha"] == report["pyDefaultAlpha"]
