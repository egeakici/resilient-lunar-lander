"""Statistical analysis of the fault suite: paired comparisons and recoverability.

Every agent in the suite plays the *same* episode seeds, so two agents can be compared
episode by episode. For a binary outcome (success or landed) the right test for such paired
data is **McNemar's exact test**: only the discordant pairs matter (episodes that one agent
lands and the other does not), and under "no difference" each discordant pair is equally
likely to go either way, so the count is Binomial(b + c, 1/2). Testing every cell inflates
false positives, so p-values are adjusted with **Holm's step-down method** within each
(agent, metric) family.

**Recoverability** of a (fault, severity) cell is judged by the best non-random agent's
*landed* rate: if no controller (not even the hand-written heuristic or a fault-aware agent)
lands in at least ``partial`` of the episodes, the cell is called *unrecoverable*. This is
an empirical label for "beyond what any of our controllers can handle", not a proof that
no controller could land.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from lander.evaluation.aggregate import wilson_interval

METRICS = ("success", "landed")
RECOVERABLE = 0.80  # best agent lands >= 80%: recoverable
PARTIAL = 0.30  # best agent lands >= 30%: partially recoverable; below: unrecoverable


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def holm(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_comparisons(
    df: pd.DataFrame, agent: str, reference: str = "baseline", alpha: float = 0.05
) -> pd.DataFrame:
    """Compare ``agent`` with ``reference`` in every faulty cell (severity > 0), by seed.

    Returns one row per (fault, severity, metric) with both rates, their Wilson intervals,
    the difference, the discordant counts, the McNemar p-value, the Holm-adjusted p-value
    (within this agent's family of cells x metrics) and a verdict.
    """
    a = df[(df["agent"] == agent) & (df["severity"] > 0)]
    r = df[(df["agent"] == reference) & (df["severity"] > 0)]
    if a.empty or r.empty:
        return pd.DataFrame()
    merged = a.merge(r, on=["fault", "severity", "seed"], suffixes=("_a", "_r"))
    rows = []
    for (fault, sev), g in merged.groupby(["fault", "severity"], sort=False):
        n = len(g)
        for metric in METRICS:
            xa = g[f"{metric}_a"].astype(bool).to_numpy()
            xr = g[f"{metric}_r"].astype(bool).to_numpy()
            b = int((xa & ~xr).sum())  # agent yes, reference no
            c = int((~xa & xr).sum())  # agent no, reference yes
            lo_a, hi_a = wilson_interval(int(xa.sum()), n)
            lo_r, hi_r = wilson_interval(int(xr.sum()), n)
            rows.append(
                {
                    "agent": agent,
                    "reference": reference,
                    "fault": fault,
                    "severity": float(sev),
                    "metric": metric,
                    "episodes": n,
                    "rate": xa.mean(),
                    "rate_lo": lo_a,
                    "rate_hi": hi_a,
                    "ref_rate": xr.mean(),
                    "ref_lo": lo_r,
                    "ref_hi": hi_r,
                    "diff": xa.mean() - xr.mean(),
                    "agent_only": b,
                    "reference_only": c,
                    "p_value": mcnemar_exact(b, c),
                }
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"].to_numpy())
    out["verdict"] = np.select(
        [(out["p_holm"] < alpha) & (out["diff"] > 0), (out["p_holm"] < alpha) & (out["diff"] < 0)],
        ["better", "worse"],
        default="no significant difference",
    )
    return out


def recoverability(
    summary: pd.DataFrame,
    exclude: tuple[str, ...] = ("random",),
    recoverable: float = RECOVERABLE,
    partial: float = PARTIAL,
) -> pd.DataFrame:
    """Classify every (fault, severity) cell by the best agent's landed rate.

    Args:
        summary: Output of :func:`lander.evaluation.fault_suite.cell_summary`.
        exclude: Agents that do not count (the random agent never lands).
        recoverable: Best landed rate at or above which a cell is "recoverable".
        partial: Best landed rate at or above which a cell is "partial"; below: "unrecoverable".
    """
    sub = summary[~summary["agent"].isin(exclude)]
    rows = []
    for (fault, sev), g in sub.groupby(["fault", "severity"], sort=False):
        best = g.loc[g["landed_rate"].idxmax()]
        rate = float(best["landed_rate"])
        label = (
            "recoverable"
            if rate >= recoverable
            else "partial"
            if rate >= partial
            else "unrecoverable"
        )
        rows.append(
            {
                "fault": fault,
                "severity": float(sev),
                "best_agent": best["agent"],
                "best_landed": rate,
                "best_landed_lo": float(best.get("landed_lo", np.nan)),
                "best_landed_hi": float(best.get("landed_hi", np.nan)),
                "class": label,
            }
        )
    return pd.DataFrame(rows)


def severity_caps(recov: pd.DataFrame) -> dict[str, float]:
    """Per fault type: the highest suite severity that is not "unrecoverable".

    Scanning severities upwards, the cap stops at the first unrecoverable cell (so a cap never
    skips over an unrecoverable severity).
    """
    caps: dict[str, float] = {}
    for fault, g in recov.groupby("fault", sort=False):
        cap = 0.0
        for _, row in g.sort_values("severity").iterrows():
            if row["class"] == "unrecoverable":
                break
            cap = float(row["severity"])
        caps[str(fault)] = cap
    return caps


CLASSES = ("recoverable", "partial", "unrecoverable")


def pooled_comparisons(
    df: pd.DataFrame,
    agent: str,
    recov: pd.DataFrame,
    reference: str = "baseline",
    metric: str = "landed",
) -> pd.DataFrame:
    """Compare ``agent`` with ``reference`` on groups of faulty cells pooled together.

    Groups: each recoverability class of :func:`recoverability` (severity > 0) and "all".
    Episodes are paired by (fault, severity, seed); the test is McNemar's exact test on the
    pooled discordant pairs. The same seeds recur in every cell, so pairs from different cells
    are not fully independent: read the p-value as a summary, the per-cell tests as the
    primary evidence.
    """
    a = df[(df["agent"] == agent) & (df["severity"] > 0)]
    r = df[(df["agent"] == reference) & (df["severity"] > 0)]
    if a.empty or r.empty:
        return pd.DataFrame()
    merged = a.merge(r, on=["fault", "severity", "seed"], suffixes=("_a", "_r"))
    classes = recov[recov["severity"] > 0][["fault", "severity", "class"]]
    merged = merged.merge(classes, on=["fault", "severity"], how="left")
    rows = []
    groups = [(c, merged[merged["class"] == c]) for c in CLASSES] + [("all", merged)]
    for group, g in groups:
        if g.empty:
            continue
        xa = g[f"{metric}_a"].astype(bool).to_numpy()
        xr = g[f"{metric}_r"].astype(bool).to_numpy()
        b, c = int((xa & ~xr).sum()), int((~xa & xr).sum())
        n = len(g)
        lo_a, hi_a = wilson_interval(int(xa.sum()), n)
        lo_r, hi_r = wilson_interval(int(xr.sum()), n)
        rows.append(
            {
                "agent": agent,
                "reference": reference,
                "cells": group,
                "n_cells": int(g.groupby(["fault", "severity"]).ngroups),
                "metric": metric,
                "episodes": n,
                "rate": xa.mean(),
                "rate_lo": lo_a,
                "rate_hi": hi_a,
                "ref_rate": xr.mean(),
                "ref_lo": lo_r,
                "ref_hi": hi_r,
                "diff": xa.mean() - xr.mean(),
                "agent_only": b,
                "reference_only": c,
                "p_value": mcnemar_exact(b, c),
            }
        )
    return pd.DataFrame(rows)


def pooled_markdown(pooled: pd.DataFrame, comparisons: pd.DataFrame, recov: pd.DataFrame) -> str:
    """Markdown for :func:`pooled_comparisons` plus the per-cell verdicts in recoverable cells."""
    rec = recov[(recov["class"] == "recoverable") & (recov["severity"] > 0)]
    rec_cells = ", ".join(f"{r['fault']} {r['severity']:g}" for _, r in rec.iterrows())
    lines = [
        "Landed rate pooled over all faulty cells of one recoverability class (and over all 16 "
        f"faulty cells), episodes paired by cell and seed. Recoverable cells: {rec_cells}. "
        "p: McNemar's exact test on the pooled discordant pairs, unadjusted; the same seeds "
        "recur in every cell, so these pairs are not fully independent and the per-cell, "
        "Holm-adjusted tests above remain the primary evidence. The classes come from the best "
        "agent per cell, so an agent can lift a cell into a better class itself.",
        "",
        "| agent | cells | agent landed | baseline landed | diff | +b/−c | p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in pooled.iterrows():
        lines.append(
            f"| {r['agent']} | {r['cells']} ({r['n_cells']}) | "
            f"{r['rate']:.1%} [{r['rate_lo']:.1%}, {r['rate_hi']:.1%}] | "
            f"{r['ref_rate']:.1%} [{r['ref_lo']:.1%}, {r['ref_hi']:.1%}] | {r['diff']:+.1%} | "
            f"+{r['agent_only']}/−{r['reference_only']} | {r['p_value']:.2g} |"
        )
    if not comparisons.empty and not rec.empty:
        keys = set(zip(rec["fault"], rec["severity"], strict=True))
        cell_keys = zip(comparisons["fault"], comparisons["severity"], strict=True)
        in_keys = np.array([k in keys for k in cell_keys], dtype=bool)
        in_rec = comparisons[in_keys & (comparisons["metric"] == "landed").to_numpy()]
        lines += [
            "",
            "Per-cell landed-rate verdicts (Holm-adjusted, from the table above) restricted to "
            "the recoverable cells:",
            "",
        ]
        for agent, g in in_rec.groupby("agent", sort=False):
            better = int((g["verdict"] == "better").sum())
            worse = int((g["verdict"] == "worse").sum())
            lines.append(
                f"- `{agent}`: {better} significantly better, {worse} significantly worse, "
                f"{len(g) - better - worse} without a significant difference (of {len(g)})."
            )
    return "\n".join(lines)


def onset_table(
    df: pd.DataFrame,
    fault: str = "main_sputter",
    min_severity: float = 0.75,
    split: int = 100,
    exclude: tuple[str, ...] = ("random",),
) -> pd.DataFrame:
    """Landed rate by fault onset (early: onset <= ``split``, late: later) in severe cells.

    Also reports which share of the landings happened with the fault already active
    (episode length > onset), i.e. not simply before the fault started.
    """
    sub = df[(df["fault"] == fault) & (df["severity"] >= min_severity) & ~df["agent"].isin(exclude)]
    rows = []
    for agent, g in sub.groupby("agent", sort=False):
        early, late = g[g["fault_onset"] <= split], g[g["fault_onset"] > split]
        landed = g[g["landed"].astype(bool)]
        rows.append(
            {
                "agent": agent,
                "episodes": len(g),
                "early_episodes": len(early),
                "early_landed": float(early["landed"].mean()) if len(early) else np.nan,
                "late_episodes": len(late),
                "late_landed": float(late["landed"].mean()) if len(late) else np.nan,
                "landings": len(landed),
                "landed_with_fault_active": float((landed["length"] > landed["fault_onset"]).mean())
                if len(landed)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def onset_markdown(
    table: pd.DataFrame, fault: str = "main_sputter", min_severity: float = 0.75, split: int = 100
) -> str:
    """Markdown for :func:`onset_table`."""
    lines = [
        f"All `{fault}` episodes with severity ≥ {min_severity:g}, split by the step at which "
        f"the fault starts (early: ≤ {split}, late: > {split}; onsets are uniform in 0–150). "
        "If the descent cannot be stopped once the fault is active, landings should come almost "
        "only from late onsets, when the lander is already low and slow.",
        "",
        "| agent | landed, early onset | landed, late onset | landings with the fault active |",
        "| --- | --- | --- | --- |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['agent']} | {r['early_landed']:.0%} (of {r['early_episodes']}) | "
            f"{r['late_landed']:.0%} (of {r['late_episodes']}) | "
            + (
                f"{r['landed_with_fault_active']:.0%} (of {r['landings']}) |"
                if r["landings"]
                else "no landings |"
            )
        )
    return "\n".join(lines)


def analysis_markdown(
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    recov: pd.DataFrame,
    caps: dict[str, float],
    agents: list[str],
    extra: dict[str, Any] | None = None,
    training_caps: dict[str, float] | None = None,
) -> str:
    """Render the analysis as Markdown (``results/fault_analysis.md``)."""

    def ci(rate: float, lo: float, hi: float) -> str:
        return f"{rate:.0%} [{lo:.0%}, {hi:.0%}]"

    lines = [
        "# Fault suite analysis",
        "",
        "Generated by `scripts/make_plots.py` from `results/fault_suite.csv`. Each cell: 100 "
        "episodes on the same seeds for every agent. **Success** = return ≥ 200; **landed** = "
        "came to rest without crashing. Brackets: 95% Wilson intervals.",
        "",
        "## Success and landed rate per cell",
    ]
    faults = list(dict.fromkeys(summary["fault"]))
    sevs = sorted(summary["severity"].unique())
    for fault in faults:
        lines += ["", f"### {fault}", ""]
        lines.append("| agent | metric | " + " | ".join(f"sev {s:g}" for s in sevs) + " |")
        lines.append("| --- | --- |" + " --- |" * len(sevs))
        for agent in agents:
            g = summary[(summary["fault"] == fault) & (summary["agent"] == agent)]
            if g.empty:
                continue
            g = g.set_index("severity")
            for metric, col in (("success", "success"), ("landed", "landed")):
                cells = [
                    ci(g.loc[s, f"{col}_rate"], g.loc[s, f"{col}_lo"], g.loc[s, f"{col}_hi"])
                    if s in g.index
                    else "n/a"
                    for s in sevs
                ]
                lines.append(f"| {agent} | {metric} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Paired comparisons with the baseline",
        "",
        "McNemar's exact test on episodes paired by seed (severity > 0), Holm-adjusted within "
        "each agent's 16 cells × 2 metrics. Only cells with an adjusted p < 0.05 are listed; "
        "'+b/−c' counts episodes only the agent (b) or only the baseline (c) got right.",
    ]
    if comparisons.empty:
        lines += ["", "_No agents to compare yet._"]
    for agent, g in comparisons.groupby("agent", sort=False):
        sig = g[g["verdict"] != "no significant difference"]
        lines += ["", f"### {agent} vs baseline", ""]
        better = g[g["verdict"] == "better"]
        worse = g[g["verdict"] == "worse"]
        lines.append(
            f"{len(better)} significantly better, {len(worse)} significantly worse, "
            f"{len(g) - len(sig)} without a significant difference (of {len(g)} tests)."
        )
        if not sig.empty:
            lines += [
                "",
                "| fault | severity | metric | agent | baseline | diff | +b/−c | p (Holm) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            for _, r in sig.sort_values(["fault", "severity", "metric"]).iterrows():
                lines.append(
                    f"| {r['fault']} | {r['severity']:g} | {r['metric']} | "
                    f"{ci(r['rate'], r['rate_lo'], r['rate_hi'])} | "
                    f"{ci(r['ref_rate'], r['ref_lo'], r['ref_hi'])} | {r['diff']:+.0%} | "
                    f"+{r['agent_only']}/−{r['reference_only']} | {r['p_holm']:.2g} |"
                )

    lines += [
        "",
        "## Recoverability",
        "",
        f"A cell is **recoverable** if the best non-random agent lands ≥ {RECOVERABLE:.0%} of "
        f"its episodes, **partial** if ≥ {PARTIAL:.0%}, and **unrecoverable** otherwise (no "
        "controller we have, including the heuristic, lands most of these episodes).",
        "",
        "| fault | " + " | ".join(f"sev {s:g}" for s in sevs if s > 0) + " |",
        "| --- |" + " --- |" * len([s for s in sevs if s > 0]),
    ]
    for fault in faults:
        g = recov[(recov["fault"] == fault) & (recov["severity"] > 0)].set_index("severity")
        cells = [
            f"{g.loc[s, 'class']} ({g.loc[s, 'best_landed']:.0%}, {g.loc[s, 'best_agent']})"
            for s in sevs
            if s > 0 and s in g.index
        ]
        lines.append(f"| {fault} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Highest severity before the first unrecoverable cell, per fault type, recomputed on "
        "the current suite:",
        "",
    ]
    lines += [f"- `{fault}`: {cap:g}" for fault, cap in caps.items()]
    if training_caps:
        used = ", ".join(f"`{f}` {c:g}" for f, c in training_caps.items())
        lines += [
            "",
            f"The v2 training curriculum used the caps {used} "
            "(`configs/faults/fault_aware_v2.yaml`), computed by the same rule before the v2 and "
            "`+filter` agents were part of the suite."
            + (
                " Where the recomputed caps are higher, an agent added since then lifted a cell "
                "just above the 30% line."
                if any(caps.get(f, c) != c for f, c in training_caps.items())
                else ""
            ),
        ]
    for title, text in (extra or {}).items():
        lines += ["", f"## {title}", "", text]
    return "\n".join(lines) + "\n"


def main_engine_margin(
    severities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    episodes: int = 20,
    steps: int = 40,
    max_sputter: float = 0.8,
) -> pd.DataFrame:
    """Net vertical acceleration with the main engine commanded on every step, per sputter level.

    Physical check of recoverability: if the mean acceleration is negative even at full
    throttle, the lander cannot stop its descent once the fault is active. Measured in Box2D
    world units (gravity is -10) between steps 5 and ``steps`` of seeded episodes 0..episodes-1.
    """
    from lander.config import EnvConfig, FaultConfig
    from lander.envs.factory import make_env

    rows = []
    for sev in severities:
        fault = FaultConfig(
            type="main_sputter", severity=sev, onset_min=0, onset_max=0, max_sputter=max_sputter
        )
        env = make_env(EnvConfig(faults=fault))
        acc = []
        for seed in range(episodes):
            env.reset(seed=seed)
            body = env.unwrapped.lander
            vys = []
            for _ in range(steps):
                env.step(2)
                vys.append(body.linearVelocity.y)
            acc.append((vys[-1] - vys[5]) / ((steps - 6) / 50.0))
        env.close()
        rows.append(
            {"severity": sev, "misfire_p": sev * max_sputter, "net_accel": float(np.mean(acc))}
        )
    return pd.DataFrame(rows)


def margin_markdown(margin: pd.DataFrame) -> str:
    """Markdown table for :func:`main_engine_margin`."""
    lines = [
        "Mean vertical acceleration (Box2D units, gravity −10) with the main engine commanded "
        "on *every* step, 20 seeded episodes per level. A negative value means the lander keeps "
        "accelerating downwards even at full throttle, so it cannot stop its descent: those "
        "sputter levels are physically unrecoverable once the fault is active.",
        "",
        "| sputter severity | misfire probability | net vertical acceleration |",
        "| --- | --- | --- |",
    ]
    for _, r in margin.iterrows():
        lines.append(f"| {r['severity']:g} | {r['misfire_p']:.2f} | {r['net_accel']:+.2f} |")
    return "\n".join(lines)


def share_above_caps(
    p_none: float,
    severity_min: float,
    severity_max: float,
    types: list[str] | tuple[str, ...],
    caps: dict[str, float],
) -> tuple[float, float]:
    """Expected share of random-fault training episodes whose severity exceeds the caps.

    Assumes :class:`lander.envs.faults.RandomFaults` without caps or curriculum (as in v1): a
    fault-free episode with probability ``p_none``, otherwise a type drawn uniformly from
    ``types`` and a severity uniformly from ``[severity_min, severity_max]``. Returns
    ``(share of faulty episodes, share of all episodes)``.
    """
    width = severity_max - severity_min
    shares = []
    for fault in types:
        cap = caps.get(fault, 1.0)
        above = (severity_max - max(cap, severity_min)) / width if width > 0 else 0.0
        shares.append(min(1.0, max(0.0, above)))
    faulty = float(np.mean(shares)) if shares else 0.0
    return faulty, faulty * (1.0 - p_none)


def outcome_table(
    df: pd.DataFrame, fault: str, severity: float, exclude: tuple[str, ...] = ("random",)
) -> pd.DataFrame:
    """Landed / crashed / time-out (truncated) / other shares per agent in one cell."""
    sub = df[(df["fault"] == fault) & (df["severity"] == severity) & ~df["agent"].isin(exclude)]
    rows = []
    for agent, g in sub.groupby("agent", sort=False):
        landed = g["landed"].astype(bool)
        crashed = g["crashed"].astype(bool)
        timeout = g["truncated"].astype(bool)
        rows.append(
            {
                "agent": agent,
                "episodes": len(g),
                "landed": float(landed.mean()),
                "crashed": float(crashed.mean()),
                "timeout": float(timeout.mean()),
                "other": float((~landed & ~crashed & ~timeout).mean()),
            }
        )
    return pd.DataFrame(rows)


def outcome_markdown(table: pd.DataFrame, fault: str, severity: float) -> str:
    """Markdown for :func:`outcome_table`."""
    lines = [
        f"How the episodes end in the `{fault}` {severity:g} cell. Time-out: still flying at "
        "the 1000-step limit (hovering). Other: the episode ended without a landing, a crash or "
        "a time-out.",
        "",
        "| agent | landed | crashed | time-out | other |",
        "| --- | --- | --- | --- | --- |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['agent']} | {r['landed']:.0%} | {r['crashed']:.0%} | {r['timeout']:.0%} | "
            f"{r['other']:.0%} |"
        )
    return "\n".join(lines)


def caps_share_markdown(
    p_none: float,
    severity_min: float,
    severity_max: float,
    types: list[str] | tuple[str, ...],
    cap_sets: dict[str, dict[str, float]],
) -> str:
    """Markdown: share of v1 training episodes above each set of caps."""
    lines = [
        f"v1 drew a fault-free episode with probability {p_none:g}, otherwise one of "
        f"{len(types)} fault types uniformly with severity U[{severity_min:g}, "
        f"{severity_max:g}]. Expected share of its training episodes with a severity above the "
        "highest severity known to be survivable (the caps):",
        "",
        "| caps | values | faulty episodes above the caps | all episodes above the caps |",
        "| --- | --- | --- | --- |",
    ]
    for name, caps in cap_sets.items():
        faulty, total = share_above_caps(p_none, severity_min, severity_max, types, caps)
        values = ", ".join(f"{f} {c:g}" for f, c in caps.items())
        lines.append(f"| {name} | {values} | {faulty:.0%} | {total:.0%} |")
    return "\n".join(lines)
