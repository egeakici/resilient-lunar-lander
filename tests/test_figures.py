"""Tests for the figure helpers (error bars, edge-case rates)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lander.evaluation import figures
from lander.evaluation.aggregate import wilson_interval


@pytest.mark.parametrize("n", [1, 10, 100, 1000])
def test_wilson_bounds_enclose_the_rate(n: int) -> None:
    for k in sorted({0, 1, n // 2, n - 1, n}):
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_interval_yerr_is_never_negative() -> None:
    mean = np.array([1.0, 0.0, 0.5, 0.5])
    lo = np.array([0.96, 0.0, 0.4, np.nan])
    hi = np.array([0.9999999999999999, 0.04, 0.6, np.nan])
    err = figures.interval_yerr(mean, lo, hi)
    assert err.shape == (2, 4)
    assert (err >= 0).all()
    np.testing.assert_allclose(err[:, 0], [0.04, 0.0], atol=1e-12)
    np.testing.assert_allclose(err[:, 2], [0.1, 0.1], atol=1e-12)
    np.testing.assert_array_equal(err[:, 3], [0.0, 0.0])


def _summary_row(agent: str, fault: str, sev: float, succ: int, landed: int, n: int = 100):
    lo, hi = wilson_interval(succ, n)
    llo, lhi = wilson_interval(landed, n)
    return {
        "agent": agent,
        "fault": fault,
        "severity": sev,
        "episodes": n,
        "mean_return": 250.0 * succ / n,
        "success_rate": succ / n,
        "success_lo": lo,
        "success_hi": hi,
        "landed_rate": landed / n,
        "landed_lo": llo,
        "landed_hi": lhi,
        "crashed_rate": 1 - landed / n,
    }


def test_clean_performance_with_perfect_and_zero_rates(tmp_path: Path) -> None:
    """Regression: a 100% (or 0%) success rate used to crash with negative yerr."""
    rows = [
        _summary_row("random", "side_engine", 0.0, 0, 0),
        _summary_row("baseline", "side_engine", 0.0, 100, 100),
        _summary_row("fault_aware", "side_engine", 0.0, 81, 95),
    ]
    out = figures.clean_performance(pd.DataFrame(rows), tmp_path / "clean.png")
    assert out.is_file() and out.stat().st_size > 0
