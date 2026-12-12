"""Combine runs and seeds: means, standard deviations, confidence intervals and tables."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# Two-sided 95% Student-t critical values by degrees of freedom (normal value beyond 30).
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    15: 2.131,
    20: 2.086,
    25: 2.060,
    30: 2.042,
}


def t_critical(df: int) -> float:
    """Two-sided 95% t critical value (conservative: rounds ``df`` down to a tabulated value)."""
    if df < 1:
        return float("nan")
    if df > 30:
        return 1.96
    return _T95[max(k for k in _T95 if k <= df)]


def mean_ci(values: np.ndarray | list[float]) -> tuple[float, float]:
    """Mean and half-width of its 95% confidence interval (Student t)."""
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float("nan")
    return float(x.mean()), float(t_critical(x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def markdown_table(df: pd.DataFrame, floatfmt: str = ".1f") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table (no extra dependency)."""

    def fmt(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return "n/a" if np.isnan(v) else format(float(v), floatfmt)
        return str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


# ------------------------------------------------------------------------------ runs


def load_final_evals(root: str | Path, experiment: str) -> pd.DataFrame:
    """One row per finished run, read from ``<root>/<experiment>/*/seed_*/final_eval.json``."""
    rows = []
    for path in sorted(Path(root, experiment).glob("*/seed_*/final_eval.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["run_dir"] = str(path.parent)
        rows.append(data)
    return pd.DataFrame(rows)


def load_eval_curves(root: str | Path, experiment: str) -> pd.DataFrame:
    """Long table (variant, seed, step, mean_return, ...) of all periodic evaluations."""
    frames = []
    for path in sorted(Path(root, experiment).glob("*/seed_*/eval.csv")):
        df = pd.read_csv(path)
        if df.empty:
            continue
        df.insert(0, "seed", int(path.parent.name.split("_")[-1]))
        df.insert(0, "variant", path.parent.parent.name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_variants(final: pd.DataFrame) -> pd.DataFrame:
    """Per-variant aggregate over seeds of the final 100-episode evaluations."""
    rows = []
    for variant, g in final.groupby("variant", sort=False):
        steps = g["steps_to_200"].astype(float)
        mean, ci = mean_ci(g["final_mean_return"])
        rows.append(
            {
                "variant": variant,
                "seeds": len(g),
                "final_mean": mean,
                "final_std": float(g["final_mean_return"].std(ddof=1))
                if len(g) > 1
                else float("nan"),
                "final_ci95": ci,
                "success_rate": float(g["final_success_rate"].mean()),
                "solved_seeds": int(g["solved"].sum()),
                # Seeds that never reached 200 count as "not solved"; the mean uses solved seeds.
                "steps_to_200": float(steps.mean()) if steps.notna().any() else float("nan"),
                "seeds_reached_200": int(steps.notna().sum()),
                "wall_time_min": float(g["wall_time_sec"].mean() / 60.0),
            }
        )
    return pd.DataFrame(rows)


def select_best_variant(summary: pd.DataFrame, tie_tolerance: float = 5.0) -> str:
    """The rule from the project brief.

    Highest final 100-episode evaluation mean (averaged over seeds). Variants within
    ``tie_tolerance`` return points of the best are tied; among tied variants, the one with
    more seeds reaching 200 and then the fewest mean steps to reach 200 wins.
    """
    if summary.empty:
        raise ValueError("no finished runs to select from")
    best = summary["final_mean"].max()
    tied = summary[summary["final_mean"] >= best - tie_tolerance].copy()
    tied["_steps"] = tied["steps_to_200"].fillna(np.inf)
    tied = tied.sort_values(
        ["seeds_reached_200", "_steps", "final_mean"], ascending=[False, True, False]
    )
    return str(tied.iloc[0]["variant"])


def curve_band(curves: pd.DataFrame, value: str = "mean_return", smooth: int = 1) -> pd.DataFrame:
    """Mean and std across seeds at each step (optionally smoothed with a rolling mean)."""
    pivot = curves.pivot_table(index="step", columns="seed", values=value)
    if smooth > 1:
        pivot = pivot.rolling(smooth, min_periods=1).mean()
    return pd.DataFrame({"mean": pivot.mean(axis=1), "std": pivot.std(axis=1, ddof=0)})
