"""Tests for the final analysis: pooled comparisons, physics tables, validation summary and the
handling of agents whose promoted model is the baseline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lander.evaluation.aggregate import permutation_test, validation_summary
from lander.evaluation.analysis import (
    mcnemar_exact,
    onset_table,
    outcome_table,
    pooled_comparisons,
    pooled_markdown,
    share_above_caps,
)
from lander.evaluation.report import (
    NO_GAIN,
    baseline_equivalent_agents,
    build_summary,
    display_label,
)

ROOT = Path(__file__).resolve().parents[1]


def _episodes(agent: str, landed: dict[tuple[str, float], list[bool]]) -> pd.DataFrame:
    rows = []
    for (fault, sev), outcomes in landed.items():
        for seed, ok in enumerate(outcomes):
            rows.append(
                {
                    "agent": agent,
                    "fault": fault,
                    "severity": sev,
                    "seed": seed,
                    "episode": seed,
                    "return": 250.0 if ok else -100.0,
                    "success": ok,
                    "landed": ok,
                    "crashed": not ok,
                    "truncated": False,
                    "length": 300,
                    "fault_onset": 50 + 20 * seed,
                    "main_engine_frames": 100,
                    "side_engine_frames": 50,
                }
            )
    return pd.DataFrame(rows)


def _recov(classes: dict[tuple[str, float], str]) -> pd.DataFrame:
    return pd.DataFrame([{"fault": f, "severity": s, "class": c} for (f, s), c in classes.items()])


def test_pooled_comparisons_counts_discordant_pairs_per_class() -> None:
    base = {("side_engine", 0.5): [True] * 4, ("sensor_noise", 0.5): [False] * 4}
    agent = {("side_engine", 0.5): [True, True, False, False], ("sensor_noise", 0.5): [True] * 4}
    df = pd.concat([_episodes("baseline", base), _episodes("x", agent)])
    recov = _recov({("side_engine", 0.5): "recoverable", ("sensor_noise", 0.5): "partial"})
    out = pooled_comparisons(df, "x", recov).set_index("cells")
    assert list(out.index) == ["recoverable", "partial", "all"]  # empty classes are skipped
    rec, part, every = out.loc["recoverable"], out.loc["partial"], out.loc["all"]
    assert (rec["agent_only"], rec["reference_only"], rec["episodes"]) == (0, 2, 4)
    assert rec["rate"] == 0.5 and rec["ref_rate"] == 1.0
    assert (part["agent_only"], part["reference_only"]) == (4, 0)
    assert (every["agent_only"], every["reference_only"], every["n_cells"]) == (4, 2, 2)
    assert every["p_value"] == pytest.approx(mcnemar_exact(4, 2))
    md = pooled_markdown(out.reset_index(), pd.DataFrame(), recov)
    assert "Recoverable cells: side_engine 0.5" in md


def test_identical_agent_has_no_discordant_pairs() -> None:
    cells = {("side_engine", 1.0): [True, False, True]}
    df = pd.concat([_episodes("baseline", cells), _episodes("same", cells)])
    out = pooled_comparisons(df, "same", _recov({("side_engine", 1.0): "recoverable"}))
    assert (out["agent_only"] == 0).all() and (out["p_value"] == 1.0).all()


def test_onset_table_splits_by_onset_and_checks_fault_was_active() -> None:
    df = _episodes("heuristic", {("main_sputter", 0.75): [False, False, False, True]})
    df.loc[:, "fault_onset"] = [10, 20, 120, 140]
    df.loc[df["landed"], "length"] = 200  # landed after the fault started at 140
    row = onset_table(df).iloc[0]
    assert row["early_episodes"] == 2 and row["early_landed"] == 0.0
    assert row["late_episodes"] == 2 and row["late_landed"] == 0.5
    assert row["landings"] == 1 and row["landed_with_fault_active"] == 1.0
    assert onset_table(_episodes("random", {("main_sputter", 1.0): [True]})).empty


def test_outcome_table_shares_sum_to_one() -> None:
    df = _episodes("baseline", {("sensor_noise", 0.25): [True, False, False, False]})
    df.loc[[1, 2], ["crashed", "truncated"]] = [False, True]
    row = outcome_table(df, "sensor_noise", 0.25).iloc[0]
    assert (row["landed"], row["crashed"], row["timeout"]) == (0.25, 0.25, 0.5)
    assert row["landed"] + row["crashed"] + row["timeout"] + row["other"] == pytest.approx(1.0)


def test_share_above_caps_matches_hand_computation() -> None:
    types = ["side_engine", "main_sputter", "sensor_noise", "sensor_delay"]
    caps = {"side_engine": 1.0, "main_sputter": 0.5, "sensor_noise": 0.5, "sensor_delay": 0.75}
    faulty, total = share_above_caps(0.3, 0.25, 1.0, types, caps)
    assert faulty == pytest.approx((0 + 2 / 3 + 2 / 3 + 1 / 3) / 4)  # 5/12
    assert total == pytest.approx(faulty * 0.7)
    assert share_above_caps(0.0, 0.25, 1.0, types, {})[0] == 0.0  # no caps: nothing above


def test_permutation_test_exact_values() -> None:
    assert permutation_test([1, 2, 3], [1, 2, 3]) == 1.0
    # 3 vs 3 completely separated: only the observed split and its mirror are as extreme.
    assert permutation_test([10, 11, 12], [1, 2, 3]) == pytest.approx(0.1)
    assert permutation_test([1, 2, 3], [10, 11, 12]) == permutation_test([10, 11, 12], [1, 2, 3])


def _write_run(root: Path, variant: str, seed: int, rows: list[dict], final: dict) -> None:
    run = root / "fault_aware_v2" / variant / f"seed_{seed}"
    run.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(run / "eval.csv", index=False)
    (run / "final_eval.json").write_text(json.dumps(final), encoding="utf-8")


def test_validation_summary_reads_logs(tmp_path: Path) -> None:
    rows = [
        {"step": 0, "robust_score": 0.48, "success_rate": 0.98, "eligible": 1},
        {"step": 100, "robust_score": 0.55, "success_rate": 0.96, "eligible": 1},
        {"step": 200, "robust_score": 0.60, "success_rate": 0.70, "eligible": 0},
    ]
    final = {
        "best_step": 100,
        "final_validation": {
            "robust_score": 0.53,
            "clean_success": 0.94,
            "eligible": False,
            "cells": {"sensor_noise:0.5": {"landed": 0.1}, "sensor_noise:0.25": {"landed": 0.5}},
        },
    }
    _write_run(tmp_path, "fault_aware_v2", 1, rows, final)
    row = validation_summary(tmp_path).iloc[0]
    assert (row["variant"], row["seed"], row["best_step"]) == ("fault_aware_v2", 1, 100)
    assert (row["step0_robust"], row["best_robust"], row["max_robust"]) == (0.48, 0.55, 0.60)
    assert (row["max_step"], row["max_clean"], row["min_clean"]) == (200, 0.70, 0.70)
    assert (row["eligible_checkpoints"], row["checkpoints"]) == (1, 2)
    assert (row["fresh_robust"], row["fresh_clean"]) == (0.53, 0.94)
    assert row["fresh_noise_cell"] == "sensor_noise:0.25" and row["fresh_noise_landed"] == 0.5
    assert validation_summary(tmp_path / "missing").empty


def _selection(results: Path, steps: dict[str, int]) -> None:
    agents = {
        name: {
            "seed": 0,
            "selected_step": step,
            "final_robust_score": 0.5,
            "final_clean_success": 1.0,
        }
        for name, step in steps.items()
    }
    (results / "fault_aware_v2_selection.json").write_text(
        json.dumps({"agents": agents}), encoding="utf-8"
    )


def test_baseline_equivalent_agents_and_label(tmp_path: Path) -> None:
    assert baseline_equivalent_agents(tmp_path) == set()
    _selection(tmp_path, {"fault_aware_v2": 100000, "fault_aware_v2_memory": 0})
    eq = baseline_equivalent_agents(tmp_path)
    assert eq == {"fault_aware_v2_memory"}
    assert NO_GAIN in display_label("fault_aware_v2_memory", eq)
    assert NO_GAIN in display_label("fault_aware_v2_memory+filter", eq)
    assert display_label("fault_aware_v2+filter", eq).endswith("+ filter")
    assert NO_GAIN not in display_label("fault_aware_v2", eq)


def test_summary_labels_equivalent_agent_and_skips_its_filter_row(tmp_path: Path) -> None:
    cells = {("sensor_noise", 0.0): [True] * 4, ("sensor_noise", 0.5): [False, False, True, True]}
    better = {("sensor_noise", 0.0): [True] * 4, ("sensor_noise", 0.5): [True] * 4}
    frames = [
        _episodes("baseline", cells),
        _episodes("fault_aware", cells),
        _episodes("fault_aware_history", cells),
        _episodes("fault_aware_v2", better),
        _episodes("fault_aware_v2_memory", cells),
        _episodes("baseline+filter", cells),
        _episodes("fault_aware_v2_memory+filter", cells),
    ]
    pd.concat(frames).to_csv(tmp_path / "fault_suite.csv", index=False)
    _selection(tmp_path, {"fault_aware_v2": 100, "fault_aware_v2_memory": 0})
    pd.DataFrame(
        [
            {
                "variant": "fault_aware_v2_memory",
                "seed": s,
                "step0_robust": 0.48,
                "best_step": 0,
                "best_robust": 0.48,
                "eligible_checkpoints": 0,
                "checkpoints": 20,
                "min_clean": 0.1,
                "fresh_robust": 0.48,
                "fresh_clean": 1.0,
                "fresh_noise_landed": 0.0,
            }
            for s in range(3)
        ]
    ).to_csv(tmp_path / "fault_aware_v2_validation.csv", index=False)
    md, data = build_summary(tmp_path)
    assert f"E: v2 + memory ({NO_GAIN})" in md
    assert "kept fine-tuning step 0 on all 3 seeds" in md
    assert "matches the baseline in all 8 episodes" in md
    assert "Not listed (promoted model = baseline" in md
    # No significance finding is reported for the baseline-equivalent agent.
    assert not any(f.startswith("E: v2 + memory") and "McNemar" in f for f in data["findings"])
    assert "1 cells" not in md


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_web_removes_equivalent_agent_files(tmp_path: Path) -> None:
    export_web = _load_script("export_web")
    docs = tmp_path / "docs"
    (docs / "models").mkdir(parents=True)
    (docs / "replays").mkdir()
    for path in (
        docs / "models" / "fault_aware_v2_memory.json",
        docs / "replays" / "fault_aware_v2_memory__noise.json",
        docs / "models" / "baseline.json",
    ):
        path.write_text("{}", encoding="utf-8")
    export_web._remove_stale(docs, {"fault_aware_v2_memory"})
    assert not (docs / "models" / "fault_aware_v2_memory.json").exists()
    assert not (docs / "replays" / "fault_aware_v2_memory__noise.json").exists()
    assert (docs / "models" / "baseline.json").exists()
    index = export_web.export_models(tmp_path / "no_models", docs, skip={"fault_aware_v2_memory"})
    assert index == []
    notes = export_web.equivalence_notes({"fault_aware_v2_memory"})
    assert len(notes) == 1 and NO_GAIN in notes[0]


def test_make_plots_training_caps_reads_v2_config() -> None:
    make_plots = _load_script("make_plots")
    caps = make_plots.training_caps(ROOT / "configs/faults/fault_aware_v2.yaml")
    assert set(caps) == {"side_engine", "main_sputter", "sensor_noise", "sensor_delay"}
    assert all(0.0 <= c <= 1.0 for c in caps.values())
    assert make_plots.training_caps(ROOT / "missing.yaml") == {}
    assert np.isfinite(list(caps.values())).all()
