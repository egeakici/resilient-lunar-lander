"""Figures for the ablation, the fault suite and the fault-aware comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lander.evaluation.aggregate import curve_band
from lander.utils.plotting import SOLVED_LINE, color, label, ordered, save, setup_style

setup_style()

DQN_AGENTS = ("baseline", "fault_aware", "fault_aware_history")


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


def degradation(summary: pd.DataFrame, fault: str, out: Path) -> Path:
    """Success rate vs severity for one fault type, one line per agent, 95% Wilson CIs."""
    fig, ax = plt.subplots()
    sub = summary[summary["fault"] == fault]
    for i, agent in enumerate(ordered(sub["agent"])):
        g = sub[sub["agent"] == agent].sort_values("severity")
        ax.plot(
            g["severity"], g["success_rate"], marker="o", color=color(agent, i), label=label(agent)
        )
        ax.fill_between(
            g["severity"],
            g["success_lo"],
            g["success_hi"],
            color=color(agent, i),
            alpha=0.15,
            linewidth=0,
        )
    ax.set(
        title=f"Robustness: {label(fault).lower()}",
        xlabel="fault severity",
        ylabel="success rate (return ≥ 200)",
        ylim=(-0.03, 1.03),
    )
    ax.set_xticks(sorted(sub["severity"].unique()))
    ax.legend(loc="best")
    return save(fig, out)


def heatmaps(summary: pd.DataFrame, out: Path, agents: list[str] | None = None) -> Path:
    """Fault type x severity -> success rate, one panel per agent."""
    agents = agents or ordered(summary["agent"])
    faults = list(dict.fromkeys(summary["fault"]))
    sevs = sorted(summary["severity"].unique())
    fig, axes = plt.subplots(1, len(agents), figsize=(3.6 * len(agents) + 1, 3.4), squeeze=False)
    im = None
    for ax, agent in zip(axes[0], agents, strict=True):
        grid = (
            summary[summary["agent"] == agent]
            .pivot_table(index="fault", columns="severity", values="success_rate")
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
                    fontsize=8,
                    color="white" if v < 0.6 else "black",
                )
        ax.set_xticks(range(len(sevs)), [f"{s:g}" for s in sevs])
        ax.set_yticks(range(len(faults)), [label(f) for f in faults] if ax is axes[0][0] else [])
        ax.set(title=label(agent), xlabel="severity")
        ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), label="success rate", shrink=0.9)
    fig.suptitle("Success rate by fault type and severity", fontweight="bold")
    return save(fig, out)


def fault_aware_comparison(summary: pd.DataFrame, out: Path, metric: str = "success_rate") -> Path:
    """2x2 grid (one panel per fault): A vs B vs C degradation curves."""
    sub = summary[summary["agent"].isin(DQN_AGENTS)]
    faults = list(dict.fromkeys(sub["fault"]))
    ncols = 2
    nrows = int(np.ceil(len(faults) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.4 * nrows), sharey=True, squeeze=False)
    for ax, fault in zip(axes.flat, faults, strict=False):
        for i, agent in enumerate(DQN_AGENTS):
            g = sub[(sub["fault"] == fault) & (sub["agent"] == agent)].sort_values("severity")
            if g.empty:
                continue
            ax.plot(g["severity"], g[metric], marker="o", color=color(agent, i), label=label(agent))
            if metric == "success_rate":
                ax.fill_between(
                    g["severity"],
                    g["success_lo"],
                    g["success_hi"],
                    color=color(agent, i),
                    alpha=0.15,
                    linewidth=0,
                )
        ax.set(title=label(fault), xlabel="fault severity")
    for ax in axes.flat[len(faults) :]:
        ax.axis("off")
    ylabel = "success rate (return ≥ 200)" if metric == "success_rate" else "mean return"
    for row in axes:
        row[0].set_ylabel(ylabel)
    axes.flat[0].legend(loc="lower left")
    fig.suptitle("Baseline vs fault-aware agents", fontweight="bold")
    return save(fig, out)


def robustness_gain(summary: pd.DataFrame, out: Path) -> Path:
    """Success-rate gain over the baseline, averaged over severities > 0, per fault type."""
    faulty = summary[(summary["severity"] > 0) & summary["agent"].isin(DQN_AGENTS)]
    mean = faulty.groupby(["fault", "agent"], sort=False)["success_rate"].mean().unstack()
    faults = list(mean.index)
    others = [a for a in DQN_AGENTS[1:] if a in mean.columns]
    fig, ax = plt.subplots()
    width = 0.8 / max(len(others), 1)
    for i, agent in enumerate(others):
        gain = (mean[agent] - mean["baseline"]) * 100
        x = np.arange(len(faults)) + (i - (len(others) - 1) / 2) * width
        ax.bar(x, gain, width, color=color(agent, i + 1), label=label(agent))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(faults)), [label(f) for f in faults], rotation=10)
    ax.set(
        title="Robustness gain over the baseline",
        ylabel="Δ success rate vs baseline (percentage points)",
    )
    ax.legend()
    return save(fig, out)


def clean_performance(summary: pd.DataFrame, out: Path) -> Path:
    """Fault-free performance (severity 0) per agent: success rate with 95% CI."""
    clean = summary[summary["severity"] == 0.0].groupby("agent", sort=False).first()
    agents = ordered(clean.index)
    clean = clean.loc[agents]
    fig, ax = plt.subplots()
    rates = clean["success_rate"].to_numpy()
    err = np.vstack(
        [rates - clean["success_lo"].to_numpy(), clean["success_hi"].to_numpy() - rates]
    )
    ax.bar(
        range(len(agents)),
        rates,
        yerr=err,
        capsize=6,
        color=[color(a, i) for i, a in enumerate(agents)],
        alpha=0.85,
    )
    for i, (r, ret) in enumerate(zip(rates, clean["mean_return"], strict=True)):
        ax.text(i, r + 0.04, f"{r:.0%}\n(return {ret:.0f})", ha="center", fontsize=8)
    ax.set_xticks(range(len(agents)), [label(a) for a in agents], rotation=10)
    ax.set(
        title="Clean-task performance (no faults)",
        ylabel="success rate (return ≥ 200)",
        ylim=(0, 1.15),
    )
    return save(fig, out)
