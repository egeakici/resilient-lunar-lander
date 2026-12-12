"""Figures for the ablation, the fault suite and the fault-aware comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lander.evaluation.aggregate import curve_band
from lander.utils.plotting import (
    SOLVED_LINE,
    color,
    is_filtered,
    label,
    linestyle,
    ordered,
    save,
    setup_style,
)

setup_style()

# Learned agents compared in the fault-aware figures (those present in the data are drawn).
DQN_AGENTS = (
    "baseline",
    "fault_aware",
    "fault_aware_history",
    "fault_aware_v2",
    "fault_aware_v2_memory",
    "fault_aware_v2_double",
    "fault_aware_v2_memory_double",
)
METRICS = {
    "success": ("success_rate", "success_lo", "success_hi", "success rate (return ≥ 200)"),
    "landed": ("landed_rate", "landed_lo", "landed_hi", "landed rate (no crash)"),
}


def interval_yerr(mean: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Asymmetric error bars ``[[mean - lo], [hi - mean]]`` for ``ax.bar(yerr=...)``.

    Clipped at 0: matplotlib rejects negative lengths, which rounding produces when an
    interval bound equals the mean (e.g. a Wilson upper bound of 0.9999999 at a rate of 1).
    NaN bounds (no interval) give zero-length bars.
    """
    mean, lo, hi = (np.asarray(a, dtype=np.float64) for a in (mean, lo, hi))
    err = np.vstack([mean - lo, hi - mean])
    return np.clip(np.nan_to_num(err, nan=0.0), 0.0, None)


def _solved_line(ax: plt.Axes) -> None:
    ax.axhline(SOLVED_LINE, color="black", linestyle="--", linewidth=1, label="solved (200)")


def learning_curves(
    curves: pd.DataFrame, out: Path, title: str, smooth: int = 3, value: str = "mean_return"
) -> Path:
    """Mean ± std (shaded, across seeds) of the smoothed eval return vs env steps."""
    fig, ax = plt.subplots()
    for i, variant in enumerate(ordered(curves["variant"])):
        g = curves[curves["variant"] == variant]
        band = curve_band(g, value, smooth)
        n_seeds = g["seed"].nunique()
        x = band.index.to_numpy() / 1000
        ax.plot(x, band["mean"], color=color(variant, i), label=f"{label(variant)} (n={n_seeds})")
        ax.fill_between(
            x,
            band["mean"] - band["std"],
            band["mean"] + band["std"],
            color=color(variant, i),
            alpha=0.2,
            linewidth=0,
        )
    _solved_line(ax)
    ax.set(
        title=title,
        xlabel="environment steps (thousands)",
        ylabel=f"greedy eval return (smoothed over {smooth} evals)",
    )
    ax.legend(loc="best")
    return save(fig, out)


def final_performance_bars(final: pd.DataFrame, out: Path, title: str) -> Path:
    """Bar = mean over seeds of the final 100-episode eval mean; error bar = std; dots = seeds."""
    fig, ax = plt.subplots()
    variants = ordered(final["variant"])
    for i, variant in enumerate(variants):
        vals = final.loc[final["variant"] == variant, "final_mean_return"].to_numpy()
        std = vals.std(ddof=1) if len(vals) > 1 else 0.0
        ax.bar(i, vals.mean(), yerr=std, color=color(variant, i), alpha=0.85, capsize=6)
        ax.scatter(
            np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)),
            vals,
            color="black",
            s=14,
            zorder=3,
        )
    _solved_line(ax)
    ax.set_xticks(range(len(variants)), [label(v) for v in variants], rotation=10)
    ax.set(title=title, ylabel="final eval return (100 episodes)")
    ax.legend(loc="lower right")
    return save(fig, out)


def _present(summary: pd.DataFrame, names: tuple[str, ...] | list[str]) -> list[str]:
    have = set(summary["agent"])
    return [n for n in names if n in have]


def _rate_axis_label(summary: pd.DataFrame) -> str:
    """``"rate over N episodes"`` when every cell has the same number of episodes."""
    counts = summary["episodes"].unique() if "episodes" in summary else []
    return f"rate over {int(counts[0])} episodes" if len(counts) == 1 else "rate"


def _rate_lines(ax: plt.Axes, sub: pd.DataFrame, agents: list[str], metric: str) -> None:
    rate, lo, hi, _ = METRICS[metric]
    for i, agent in enumerate(agents):
        g = sub[sub["agent"] == agent].sort_values("severity")
        if g.empty:
            continue
        c = color(agent, i)
        ax.plot(
            g["severity"],
            g[rate],
            marker="o",
            markersize=4,
            color=c,
            linestyle=linestyle(agent),
            label=label(agent),
        )
        if lo in g:
            ax.fill_between(g["severity"], g[lo], g[hi], color=c, alpha=0.12, linewidth=0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(sorted(sub["severity"].unique()))


def degradation(summary: pd.DataFrame, fault: str, out: Path) -> Path:
    """Success and landed rate vs severity for one fault type, one line per agent (95% CIs).

    The random agent (always 0) is omitted; agents behind a sensor filter are dashed.
    """
    sub = summary[(summary["fault"] == fault) & (summary["agent"] != "random")]
    agents = ordered(sub["agent"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, metric in zip(axes, METRICS, strict=True):
        _rate_lines(ax, sub, agents, metric)
        ax.set(title=METRICS[metric][3].split(" (")[0].capitalize(), xlabel="fault severity")
    axes[0].set_ylabel(_rate_axis_label(sub))
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Robustness: {label(fault).lower()}", fontweight="bold")
    return save(fig, out)


def heatmaps(summary: pd.DataFrame, out: Path, agents: list[str] | None = None) -> Path:
    """Fault type x severity -> success rate (top row) and landed rate (bottom row), per agent.

    By default every agent except random and the sensor-filter entries is shown.
    """
    agents = agents or [
        a for a in ordered(summary["agent"]) if a != "random" and not is_filtered(a)
    ]
    faults = list(dict.fromkeys(summary["fault"]))
    sevs = sorted(summary["severity"].unique())
    fig, axes = plt.subplots(2, len(agents), figsize=(2.9 * len(agents) + 1.2, 6.4), squeeze=False)
    im = None
    for row, metric in enumerate(METRICS):
        rate = METRICS[metric][0]
        for col, agent in enumerate(agents):
            ax = axes[row][col]
            grid = (
                summary[summary["agent"] == agent]
                .pivot_table(index="fault", columns="severity", values=rate)
                .reindex(index=faults, columns=sevs)
            )
            im = ax.imshow(grid.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
            for (r, c), v in np.ndenumerate(grid.to_numpy()):
                if not np.isnan(v):
                    ax.text(
                        c,
                        r,
                        f"{v:.0%}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if v < 0.6 else "black",
                    )
            ax.set_xticks(range(len(sevs)), [f"{s:g}" for s in sevs], fontsize=8)
            ax.set_yticks(range(len(faults)), [label(f) for f in faults] if col == 0 else [])
            ax.grid(False)
            if row == 0:
                ax.set_title(label(agent), fontsize=9)
            else:
                ax.set_xlabel("severity")
        axes[row][0].set_ylabel(metric, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="rate", shrink=0.8)
    fig.suptitle(
        "Success (top) and landed (bottom) rate by fault type and severity", fontweight="bold"
    )
    return save(fig, out)


def fault_aware_comparison(summary: pd.DataFrame, out: Path) -> Path:
    """Grid: one column per fault, success (top) and landed (bottom) rate vs severity."""
    agents = _present(summary, DQN_AGENTS)
    sub = summary[summary["agent"].isin(agents)]
    faults = list(dict.fromkeys(sub["fault"]))
    fig, axes = plt.subplots(
        2, len(faults), figsize=(3.6 * len(faults), 6.6), sharey=True, squeeze=False
    )
    for col, fault in enumerate(faults):
        for row, metric in enumerate(METRICS):
            ax = axes[row][col]
            _rate_lines(ax, sub[sub["fault"] == fault], agents, metric)
            if row == 0:
                ax.set_title(label(fault))
            else:
                ax.set_xlabel("fault severity")
    axes[0][0].set_ylabel("success rate")
    axes[1][0].set_ylabel("landed rate")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=min(len(agents), 5), bbox_to_anchor=(0.5, 0.0)
    )
    letters = [label(a).split(":")[0] for a in agents if a != "baseline"]
    fig.suptitle(
        "Baseline vs fault-aware agents" + (f" ({', '.join(letters)})" if letters else ""),
        fontweight="bold",
    )
    return save(fig, out)


def robustness_gain(summary: pd.DataFrame, out: Path) -> Path:
    """Change vs the baseline, averaged over severities > 0, per fault type (both metrics)."""
    candidates = [a for a in DQN_AGENTS[1:] if a in set(summary["agent"])]
    candidates += [a for a in ordered(summary["agent"]) if is_filtered(a) and a != "random"]
    faulty = summary[summary["severity"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, metric in zip(axes, METRICS, strict=True):
        rate = METRICS[metric][0]
        mean = faulty.groupby(["fault", "agent"], sort=False)[rate].mean().unstack()
        others = [a for a in candidates if a in mean.columns]
        faults = list(mean.index)
        width = 0.8 / max(len(others), 1)
        for i, agent in enumerate(others):
            gain = (mean[agent] - mean["baseline"]) * 100
            x = np.arange(len(faults)) + (i - (len(others) - 1) / 2) * width
            ax.bar(
                x,
                gain,
                width,
                color=color(agent, i + 1),
                label=label(agent),
                hatch="//" if is_filtered(agent) else None,
                edgecolor="white",
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(faults)), [label(f) for f in faults], rotation=20, ha="right")
        ax.set(title=f"Δ {metric} rate vs baseline")
    axes[0].set_ylabel("percentage points (mean over severities 0.25–1)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.suptitle("Robustness gain over the baseline", fontweight="bold")
    return save(fig, out)


def clean_performance(summary: pd.DataFrame, out: Path) -> Path:
    """Fault-free performance (severity 0): success and landed rate per agent with 95% CIs."""
    clean = summary[summary["severity"] == 0.0].groupby("agent", sort=False).first()
    agents = ordered(clean.index)
    clean = clean.loc[agents]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.9 * len(agents) + 2), 4.4))
    x = np.arange(len(agents))
    width = 0.38
    for j, metric in enumerate(METRICS):
        rate, lo, hi, _ = METRICS[metric]
        rates = clean[rate].to_numpy()
        lows = clean[lo].to_numpy() if lo in clean else rates
        highs = clean[hi].to_numpy() if hi in clean else rates
        ax.bar(
            x + (j - 0.5) * width,
            rates,
            width,
            yerr=interval_yerr(rates, lows, highs),
            capsize=3,
            color=[color(a, i) for i, a in enumerate(agents)],
            alpha=0.9 if metric == "success" else 0.45,
            edgecolor="black",
            linewidth=0.4,
            label=metric,
        )
    for i, r in enumerate(clean["success_rate"]):
        ax.text(i, 1.06, f"{r:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, [label(a) for a in agents], rotation=25, ha="right")
    ax.set(
        title="Clean-task performance (no faults): success (solid) and landed (light)",
        ylabel=_rate_axis_label(clean),
        ylim=(0, 1.13),
    )
    return save(fig, out)


def validation_curves(curves: pd.DataFrame, out: Path, smooth: int = 1) -> Path:
    """v2 runs: validation robustness score and clean success vs steps (mean ± std over seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    panels = (
        ("robust_score", "robustness score (mean landed rate, validation faults)"),
        ("success_rate", "clean success rate (validation)"),
    )
    for ax, (value, title) in zip(axes, panels, strict=True):
        for i, variant in enumerate(ordered(curves["variant"])):
            g = curves[curves["variant"] == variant]
            band = curve_band(g, value, smooth)
            x = band.index.to_numpy() / 1000
            c = color(variant, i)
            ax.plot(x, band["mean"], color=c, label=f"{label(variant)} (n={g['seed'].nunique()})")
            ax.fill_between(
                x,
                band["mean"] - band["std"],
                band["mean"] + band["std"],
                color=c,
                alpha=0.2,
                linewidth=0,
            )
        ax.set(title=title, xlabel="fine-tuning steps (thousands)", ylim=(-0.03, 1.03))
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1, label="eligibility (95%)")
    axes[1].legend(loc="lower left")
    fig.suptitle("v2 fine-tuning: validation during training", fontweight="bold")
    return save(fig, out)


def filter_effect(summary: pd.DataFrame, out: Path) -> Path:
    """Landed rate with vs without the sensor filter: one row per agent, one column per fault."""
    filtered = [a for a in ordered(summary["agent"]) if is_filtered(a)]
    pairs = [(a.removesuffix("+filter"), a) for a in filtered]
    pairs = [(b, f) for b, f in pairs if b in set(summary["agent"])]
    faults = list(dict.fromkeys(summary["fault"]))
    fig, axes = plt.subplots(
        len(pairs),
        len(faults),
        figsize=(3.4 * len(faults), 2.6 * len(pairs) + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, pair in enumerate(pairs):
        for col, fault in enumerate(faults):
            ax = axes[row][col]
            _rate_lines(ax, summary[summary["fault"] == fault], list(pair), "landed")
            if row == 0:
                ax.set_title(label(fault))
            if row == len(pairs) - 1:
                ax.set_xlabel("fault severity")
        axes[row][0].set_ylabel("landed rate")
        axes[row][0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        "Effect of the sensor filter on the landed rate (solid: without, dashed: with; 95% CIs)",
        fontweight="bold",
    )
    return save(fig, out)
