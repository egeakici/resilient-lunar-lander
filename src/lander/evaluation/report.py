"""Generate ``results/summary.md`` (and ``summary.json`` for the website) from result files.

Every number is read from files produced by the scripts; sections whose inputs do not exist
yet are emitted as clearly marked placeholders. Nothing here is hand-written data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from lander.evaluation.fault_suite import cell_summary
from lander.utils.plotting import label

PENDING = "_Pending: {what}._"


def _pct(x: float) -> str:
    return f"{x:.0%}"


def baselines_section(results: Path) -> tuple[str, list[str]]:
    path = results / "baselines.csv"
    if not path.is_file():
        return PENDING.format(what="run `scripts/evaluate.py` for random and heuristic"), []
    df = pd.read_csv(path)
    lines, findings = [], []
    for agent, g in df.groupby("agent", sort=False):
        lines.append(
            f"- **{label(agent)}**: mean return {g['return'].mean():.1f}"
            f" ± {g['return'].std(ddof=0):.1f}, "
            f"landed {_pct(g['landed'].mean())}, crashed {_pct(g['crashed'].mean())}, "
            f"success (≥200) {_pct(g['success'].mean())} over {len(g)} episodes."
        )
    if "heuristic" in set(df["agent"]):
        h = df[df["agent"] == "heuristic"]
        findings.append(
            f"The hand-written heuristic controller scores {h['return'].mean():.0f} on average and "
            f"lands {_pct(h['landed'].mean())} of episodes: a strong reference for the DQN agents."
        )
    return "\n".join(lines) + f"\n\nSource: `{path.as_posix()}`.", findings


def ablation_section(results: Path) -> tuple[str, list[str]]:
    path = results / "ablation_summary.csv"
    sel_path = results / "baseline_selection.json"
    if not path.is_file() or not sel_path.is_file():
        return PENDING.format(what="run round 1 (`run_ablation.py`) and `select_baseline.py`"), []
    summary = pd.read_csv(path)
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    lines = []
    for _, r in summary.iterrows():
        steps = (
            "never reached 200"
            if pd.isna(r["steps_to_200"])
            else (f"reached 200 after {r['steps_to_200'] / 1000:.0f}k steps on average")
        )
        lines.append(
            f"- **{label(r['variant'])}**: final return {r['final_mean']:.1f} ± "
            f"{0 if pd.isna(r['final_std']) else r['final_std']:.1f} over {int(r['seeds'])} seeds, "
            f"success {_pct(r['success_rate'])}, {steps}, {r['wall_time_min']:.0f} min per run."
        )
    best = summary.set_index("variant").loc[sel["variant"]]
    finding = (
        f"In the ablation, {label(sel['variant'])} performed best with a final mean return of "
        f"{best['final_mean']:.0f} over {int(best['seeds'])} seeds; it becomes the baseline agent."
    )
    text = "\n".join(lines) + (
        f"\n\nSelected baseline: **{label(sel['variant'])}** (seed {sel['seed']}). "
        f"Rule: {sel['rule']}.\n\nSources: `{path.as_posix()}`, `{sel_path.as_posix()}`."
    )
    return text, [finding]


def _suite_summary(results: Path) -> pd.DataFrame | None:
    path = results / "fault_suite.csv"
    return cell_summary(pd.read_csv(path)) if path.is_file() else None


def robustness_section(summary: pd.DataFrame | None) -> tuple[str, list[str]]:
    if summary is None or "baseline" not in set(summary["agent"]):
        return PENDING.format(what="run `run_fault_suite.py` with models/baseline.pt"), []
    base = summary[summary["agent"] == "baseline"]
    clean = base[base["severity"] == 0.0]["success_rate"].iloc[0]
    lines = [f"Clean success rate of the baseline: **{_pct(clean)}**.", ""]
    worst_fault, worst_rate = None, 2.0
    for fault, g in base.groupby("fault", sort=False):
        by_sev = g.set_index("severity")["success_rate"]
        cells = ", ".join(f"{_pct(v)} at {s:g}" for s, v in by_sev.items() if s > 0)
        lines.append(f"- **{label(fault)}**: success {cells}.")
        if by_sev.get(1.0, 2.0) < worst_rate:
            worst_fault, worst_rate = fault, by_sev.get(1.0, 2.0)
    findings = [
        f"The baseline DQN lands successfully in {_pct(clean)} of fault-free episodes; the most "
        f"damaging fault at full severity is {label(worst_fault).lower()} "
        f"(success drops to {_pct(worst_rate)})."
    ]
    return "\n".join(lines) + "\n\nSource: `results/fault_suite.csv`.", findings


def fault_aware_section(summary: pd.DataFrame | None) -> tuple[str, list[str]]:
    agents = ("baseline", "fault_aware", "fault_aware_history")
    if summary is None or not set(agents) <= set(summary["agent"]):
        return PENDING.format(
            what="run round 2 (`train_fault_aware.py`) and re-run `run_fault_suite.py`"
        ), []
    sub = summary[summary["agent"].isin(agents)]
    faulty = sub[sub["severity"] > 0].groupby(["fault", "agent"], sort=False)["success_rate"].mean()
    clean = sub[sub["severity"] == 0].groupby("agent", sort=False).first()
    lines = ["Mean success rate over severities 0.25–1.0:", ""]
    lines.append("| fault | " + " | ".join(label(a) for a in agents) + " |")
    lines.append("| --- |" + " --- |" * len(agents))
    for fault in dict.fromkeys(sub["fault"]):
        lines.append(
            f"| {label(fault)} | " + " | ".join(_pct(faulty[(fault, a)]) for a in agents) + " |"
        )
    lines += ["", "Clean (no fault) performance:", ""]
    for a in agents:
        lines.append(
            f"- **{label(a)}**: success {_pct(clean.loc[a, 'success_rate'])}, "
            f"mean return {clean.loc[a, 'mean_return']:.1f}."
        )
    overall = sub[sub["severity"] > 0].groupby("agent")["success_rate"].mean()
    findings = [
        "Averaged over all faults and severities, success rates are "
        + ", ".join(f"{_pct(overall[a])} for {label(a).split(': ')[-1]}" for a in agents)
        + ".",
        "Without faults the success rates are "
        + ", ".join(
            f"{_pct(clean.loc[a, 'success_rate'])} ({label(a).split(': ')[-1]})" for a in agents
        )
        + ": this is the clean-task cost (or benefit) of training for robustness.",
    ]
    return "\n".join(lines) + "\n\nSource: `results/fault_suite.csv`.", findings


def build_summary(results: Path) -> tuple[str, dict[str, Any]]:
    """Return the Markdown summary and a JSON-serialisable dict of key findings."""
    suite = _suite_summary(results)
    sections = [
        ("Reference agents", *baselines_section(results)),
        ("DQN ablation (round 1)", *ablation_section(results)),
        ("Robustness of the baseline agent", *robustness_section(suite)),
        ("Fault-aware training (round 2)", *fault_aware_section(suite)),
    ]
    findings = [f for _, _, fs in sections for f in fs]
    md = [
        "# Results summary",
        "",
        "Generated by `scripts/make_plots.py` from the files in `results/`. "
        "Every number below is computed from those files.",
        "",
        "## Key findings",
        "",
    ]
    md += [f"{i}. {f}" for i, f in enumerate(findings, 1)] or [PENDING.format(what="experiments")]
    for title, text, _ in sections:
        md += ["", f"## {title}", "", text]
    return "\n".join(md) + "\n", {"findings": findings}
