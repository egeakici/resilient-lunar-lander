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
    # Rounding can put a bound a hair on the wrong side of p (e.g. 0.9999999 at p = 1).
    return max(0.0, min(p, center - half)), min(1.0, max(p, center + half))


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


def validation_summary(root: str | Path, experiment: str = "fault_aware_v2") -> pd.DataFrame:
    """One row per robust fine-tuning run: what validation saw at step 0, at the selected
    checkpoint, at its best checkpoint of any kind and on the fresh re-check.

    Reads ``<root>/<experiment>/<variant>/seed_*/eval.csv`` and ``final_eval.json``. Columns:
    ``step0_*`` (the initial weights = the baseline), ``best_*`` (the checkpoint robust
    selection kept), ``max_*`` (highest robustness score among later checkpoints, eligible or
    not), ``eligible_checkpoints`` / ``checkpoints`` (evaluations after step 0 with clean
    success at or above the threshold), ``min_clean`` (lowest clean success after step 0),
    ``fresh_*`` (the kept checkpoint on fresh validation seeds) and ``fresh_noise_landed``
    (landed rate in the lowest sensor-noise validation cell on the fresh seeds).
    """
    rows = []
    for path in sorted(Path(root, experiment).glob("*/seed_*/eval.csv")):
        ev = pd.read_csv(path)
        if ev.empty or "robust_score" not in ev:
            continue
        final_path = path.with_name("final_eval.json")
        fin = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else {}
        fresh = fin.get("final_validation", {})
        start, later = ev[ev["step"] == 0], ev[ev["step"] > 0]
        best_step = fin.get("best_step")
        best = ev[ev["step"] == best_step]
        top = later.loc[later["robust_score"].idxmax()] if len(later) else None
        noise = sorted(k for k in fresh.get("cells", {}) if k.startswith("sensor_noise:"))
        rows.append(
            {
                "variant": path.parent.parent.name,
                "seed": int(path.parent.name.split("_")[-1]),
                "step0_robust": float(start["robust_score"].iloc[0]) if len(start) else np.nan,
                "step0_clean": float(start["success_rate"].iloc[0]) if len(start) else np.nan,
                "best_step": best_step,
                "best_robust": float(best["robust_score"].iloc[0]) if len(best) else np.nan,
                "best_clean": float(best["success_rate"].iloc[0]) if len(best) else np.nan,
                "max_step": int(top["step"]) if top is not None else None,
                "max_robust": float(top["robust_score"]) if top is not None else np.nan,
                "max_clean": float(top["success_rate"]) if top is not None else np.nan,
                "eligible_checkpoints": int((later["eligible"] == 1).sum()),
                "checkpoints": len(later),
                "min_clean": float(later["success_rate"].min()) if len(later) else np.nan,
                "fresh_robust": fresh.get("robust_score", np.nan),
                "fresh_clean": fresh.get("clean_success", np.nan),
                "fresh_eligible": fresh.get("eligible"),
                "fresh_noise_cell": noise[0] if noise else None,
                "fresh_noise_landed": fresh["cells"][noise[0]]["landed"] if noise else np.nan,
            }
        )
    return pd.DataFrame(rows)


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


def permutation_test(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Exact two-sided permutation test for a difference in means (all relabelings).

    With ``n`` values per group the smallest attainable p-value is ``2 / C(2n, n)`` (0.1 for
    3 vs 3 seeds), so small seed counts cannot show a significant difference.
    """
    from itertools import combinations

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    pooled = np.concatenate([x, y])
    observed = abs(x.mean() - y.mean())
    n, total, extreme = len(x), 0, 0
    for idx in combinations(range(len(pooled)), n):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(idx)] = True
        diff = abs(pooled[mask].mean() - pooled[~mask].mean())
        extreme += diff >= observed - 1e-12
        total += 1
    return extreme / total
