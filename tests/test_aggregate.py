"""Tests for aggregation, CIs, model selection and the fault suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lander.evaluation.aggregate import (
    curve_band,
    load_eval_curves,
    load_final_evals,
    markdown_table,
    mean_ci,
    select_best_variant,
    summarize_variants,
    wilson_interval,
)
from lander.evaluation.fault_suite import SuiteConfig, cell_summary, run_suite, summary_markdown

ROOT = Path(__file__).resolve().parents[1]


def test_mean_ci() -> None:
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert half == pytest.approx(4.303 * 1.0 / np.sqrt(3))
    assert np.isnan(mean_ci([5.0])[1])


def test_wilson_interval() -> None:
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3) and hi == pytest.approx(0.596, abs=1e-3)
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0 and 0 < hi < 0.05
    assert wilson_interval(100, 100)[1] == pytest.approx(1.0)


def test_markdown_table() -> None:
    df = pd.DataFrame({"a": ["x", "y"], "b": [1.234, float("nan")]})
    assert markdown_table(df, ".2f").splitlines() == [
        "| a | b |",
        "| --- | --- |",
        "| x | 1.23 |",
        "| y | n/a |",
    ]


def _summary(rows: list[tuple[str, float, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"variant": v, "final_mean": m, "steps_to_200": s, "seeds_reached_200": n}
            for v, m, s, n in rows
        ]
    )


def test_select_best_variant_by_mean() -> None:
    s = _summary(
        [("dqn", 210, 100_000, 3), ("double", 250, 300_000, 3), ("dueling", 230, 50_000, 3)]
    )
    assert select_best_variant(s) == "double"


def test_select_best_variant_tie_breaks_on_steps() -> None:
    s = _summary([("dqn", 250, 300_000, 3), ("double", 247, 150_000, 3), ("dueling", 200, 1, 3)])
    assert select_best_variant(s, tie_tolerance=5) == "double"
    assert select_best_variant(s, tie_tolerance=1) == "dqn"


def test_select_best_variant_prefers_seeds_reaching_200() -> None:
    s = _summary([("dqn", 250, float("nan"), 2), ("double", 248, 400_000, 3)])
    assert select_best_variant(s) == "double"


def _fake_run(root: Path, variant: str, seed: int, final: float, evals: list[float]) -> None:
    run = root / "ablation" / variant / f"seed_{seed}"
    run.mkdir(parents=True)
    steps = [10_000 * (i + 1) for i in range(len(evals))]
    pd.DataFrame({"step": steps, "mean_return": evals}).to_csv(run / "eval.csv", index=False)
    hit = [s for s, e in zip(steps, evals, strict=True) if e >= 200]
    (run / "final_eval.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "seed": seed,
                "checkpoint": "best.pt",
                "final_mean_return": final,
                "final_success_rate": 0.9,
                "solved": final >= 200,
                "steps_to_200": hit[0] if hit else None,
                "wall_time_sec": 600.0,
            }
        )
    )


def test_load_and_summarize_runs(tmp_path: Path) -> None:
    _fake_run(tmp_path, "dqn", 0, 210, [0, 100, 210])
    _fake_run(tmp_path, "dqn", 1, 190, [0, 150, 190])
    _fake_run(tmp_path, "dueling", 0, 240, [50, 220, 240])
    final = load_final_evals(tmp_path, "ablation")
    assert len(final) == 3
    summary = summarize_variants(final).set_index("variant")
    assert summary.loc["dqn", "final_mean"] == 200
    assert summary.loc["dqn", "seeds_reached_200"] == 1
    assert summary.loc["dqn", "steps_to_200"] == 30_000
    assert summary.loc["dueling", "wall_time_min"] == 10
    curves = load_eval_curves(tmp_path, "ablation")
    band = curve_band(curves[curves["variant"] == "dqn"])
    assert band.loc[20_000, "mean"] == 125


def test_fault_suite_tiny(tmp_path: Path) -> None:
    suite = SuiteConfig.load(ROOT / "configs" / "faults" / "suite.yaml")
    suite.episodes = 2
    suite.severities = [0.0, 1.0]
    suite.faults = ["side_engine", "sensor_noise"]
    df = run_suite(["random", "heuristic"], suite, tmp_path / "cells", workers=1)
    assert len(df) == 2 * 2 * 2 * 2
    assert set(df["agent"]) == {"random", "heuristic"}
    # every agent sees the same scenarios: identical seeds and onsets per cell
    a = df[(df["agent"] == "random")][["fault", "severity", "seed", "fault_onset"]].reset_index(
        drop=True
    )
    b = df[(df["agent"] == "heuristic")][["fault", "severity", "seed", "fault_onset"]].reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(a, b)
    cached = run_suite(["random", "heuristic"], suite, tmp_path / "cells", workers=1)
    pd.testing.assert_frame_equal(df, cached)
    summary = cell_summary(df)
    assert {"success_rate", "success_lo", "success_hi"} <= set(summary.columns)
    assert "## side_engine: success rate" in summary_markdown(summary, suite)
