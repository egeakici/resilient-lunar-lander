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


def _pct1(x: float) -> str:
    return f"{x:.1%}"


def _cells(n: int) -> str:
    return f"{n} cell" if n == 1 else f"{n} cells"


NO_GAIN = "no improvement found = baseline"


def baseline_equivalent_agents(results: Path) -> set[str]:
    """v2 agents whose promoted model is the fine-tuning start (step 0), i.e. the baseline.

    Robust selection always keeps step 0 as a candidate; if it wins on the selected seed, the
    promoted model has the baseline's weights (for the memory agent: widened input with the
    baseline in the newest-observation columns, so the same Q-values). Such an agent is not a
    separate result: it is reported, labelled, but left out of figures, GIFs and the website.
    """
    path = results / "fault_aware_v2_selection.json"
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name for name, info in data.get("agents", {}).items() if info.get("selected_step") == 0}


def display_label(agent: str, equivalent: set[str]) -> str:
    """:func:`label`, plus a note for agents whose promoted model is the baseline."""
    base = agent.removesuffix("+filter")
    text = label(base) + (" + filter" if agent != base else "")
    return f"{text} ({NO_GAIN})" if base in equivalent else text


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
    clean = base[base["severity"] == 0.0].iloc[0]
    lines = [
        f"Clean performance of the baseline: success **{_pct(clean['success_rate'])}**, "
        f"landed **{_pct(clean['landed_rate'])}**.",
        "",
    ]
    worst_fault, worst_rate = None, 2.0
    for fault, g in base.groupby("fault", sort=False):
        g = g.set_index("severity")
        cells = ", ".join(
            f"{_pct(r['success_rate'])} / {_pct(r['landed_rate'])} at {s:g}"
            for s, r in g.iterrows()
            if s > 0
        )
        lines.append(f"- **{label(fault)}** (success / landed): {cells}.")
        if 1.0 in g.index and g.loc[1.0, "landed_rate"] < worst_rate:
            worst_fault, worst_rate = fault, g.loc[1.0, "landed_rate"]
    findings = [f"The baseline DQN lands {_pct(clean['landed_rate'])} of fault-free episodes"]
    if worst_fault is not None:
        findings[0] += (
            f"; the most damaging fault at full severity is {label(worst_fault).lower()} "
            f"(landed rate drops to {_pct(worst_rate)})"
        )
    findings[0] += "."
    return "\n".join(lines) + "\n\nSource: `results/fault_suite.csv`.", findings


def _comparison_table(
    summary: pd.DataFrame, agents: list[str], equivalent: set[str] | None = None
) -> list[str]:
    sub = summary[summary["agent"].isin(agents)]
    faulty = sub[sub["severity"] > 0].groupby(["fault", "agent"], sort=False)
    clean = sub[sub["severity"] == 0].groupby("agent", sort=False).first()
    lines = [
        "Mean over severities 0.25–1.0, success / landed:",
        "",
        "| fault | " + " | ".join(display_label(a, equivalent or set()) for a in agents) + " |",
        "| --- |" + " --- |" * len(agents),
    ]
    succ, land = faulty["success_rate"].mean(), faulty["landed_rate"].mean()
    for fault in dict.fromkeys(sub["fault"]):
        cells = [f"{_pct(succ[(fault, a)])} / {_pct(land[(fault, a)])}" for a in agents]
        lines.append(f"| {label(fault)} | " + " | ".join(cells) + " |")
    clean_cells = [
        f"{_pct(clean.loc[a, 'success_rate'])} / {_pct(clean.loc[a, 'landed_rate'])}"
        for a in agents
    ]
    lines.append("| **no fault** | " + " | ".join(clean_cells) + " |")
    return lines


def _significance(results: Path, agent: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    path = results / "fault_comparisons.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df = df[(df["agent"] == agent) & (df["metric"] == "landed")]
    return df[df["verdict"] == "better"], df[df["verdict"] == "worse"]


def _cells_text(df: pd.DataFrame) -> str:
    return ", ".join(f"{label(r['fault']).lower()} {r['severity']:g}" for _, r in df.iterrows())


def fault_aware_section(summary: pd.DataFrame | None, results: Path) -> tuple[str, list[str]]:
    agents = ["baseline", "fault_aware", "fault_aware_history"]
    if summary is None or not set(agents) <= set(summary["agent"]):
        return PENDING.format(
            what="run round 2 (`train_fault_aware.py`) and re-run `run_fault_suite.py`"
        ), []
    lines = _comparison_table(summary, agents)
    findings = []
    for agent in agents[1:]:
        sig = _significance(results, agent)
        if sig is None:
            continue
        better, worse = sig
        text = (
            f"v1 {label(agent).split(': ')[-1]} vs baseline (landed rate, paired McNemar test, "
            f"Holm-corrected): significantly better in {_cells(len(better))}"
            + (f" ({_cells_text(better)})" if len(better) else "")
            + f", significantly worse in {len(worse)}"
            + (f" ({_cells_text(worse)})" if len(worse) else "")
            + "."
        )
        lines += ["", f"- {text}"]
        findings.append(text)
    clean = (
        summary[(summary["severity"] == 0) & summary["agent"].isin(agents)].groupby("agent").first()
    )
    findings.append(
        "Without faults the success rates are "
        + ", ".join(
            f"{_pct(clean.loc[a, 'success_rate'])} ({label(a).split(': ')[-1]})" for a in agents
        )
        + ": the clean-task cost of the v1 fault training."
    )
    return "\n".join(
        lines
    ) + "\n\nSources: `results/fault_suite.csv`, `results/fault_comparisons.csv`.", findings


def analysis_section(results: Path) -> tuple[str, list[str]]:
    path = results / "fault_recoverability.json"
    if not path.is_file():
        return PENDING.format(what="run `make_plots.py` after the fault suite"), []
    data = json.loads(path.read_text(encoding="utf-8"))
    cells = pd.DataFrame(data["cells"])
    bad = cells[(cells["class"] == "unrecoverable") & (cells["severity"] > 0)]
    caps = data["severity_caps"]
    used = data.get("training_caps") or caps
    text = (
        "Cells where no agent (including the heuristic) lands at least 30% of the episodes: "
        + (_cells_text(bad) if len(bad) else "none")
        + ". Severity caps used for the v2 training curriculum (computed before the v2 and "
        "+filter agents existed): "
        + ", ".join(f"{label(f).lower()} {c:g}" for f, c in used.items())
    )
    if used != caps:
        text += "; recomputed on the current suite: " + ", ".join(
            f"{label(f).lower()} {c:g}" for f, c in caps.items()
        )
    text += ". Details: `results/fault_analysis.md`."
    return text, [text]


def _matches_baseline(results: Path, agent: str) -> int | None:
    """Number of fault-suite episodes if ``agent`` matches the baseline in every one, else None."""
    path = results / "fault_suite.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path, usecols=["agent", "fault", "severity", "seed", "return", "landed"])
    keys = ["fault", "severity", "seed"]
    a = df[df["agent"] == agent].set_index(keys).sort_index()
    b = df[df["agent"] == "baseline"].set_index(keys).sort_index()
    if a.empty or not a.index.equals(b.index):
        return None
    same = (a["landed"] == b["landed"]) & ((a["return"] - b["return"]).abs() < 1e-6)
    return len(a) if bool(same.all()) else None


def _pooled_text(results: Path, agent: str) -> str | None:
    path = results / "fault_pooled_comparisons.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    df = df[df["agent"] == agent].set_index("cells")
    if df.empty:
        return None
    parts = []
    for group, name in (("recoverable", "recoverable"), ("partial", "partial"), ("all", "faulty")):
        if group not in df.index:
            continue
        r = df.loc[group]
        parts.append(
            f"{r['rate']:.1%} vs {r['ref_rate']:.1%} on the {int(r['n_cells'])} {name} cells "
            f"({r['diff'] * 100:+.1f} points, +{int(r['agent_only'])}/−{int(r['reference_only'])}"
            f", p = {r['p_value']:.2g})"
        )
    return "landed " + "; ".join(parts)


def _validation_lines(results: Path, equivalent: set[str]) -> tuple[list[str], list[str]]:
    path = results / "fault_aware_v2_validation.csv"
    if not path.is_file():
        return [], []
    val = pd.read_csv(path)
    lines, findings = [], []
    for variant, g in val.groupby("variant", sort=False):
        g = g.sort_values("seed")
        name = display_label(variant, equivalent)
        start = g["step0_robust"].iloc[0]
        if variant in equivalent:
            text = (
                f"{name} kept fine-tuning step 0 on all {len(g)} seeds: "
                f"{int(g['eligible_checkpoints'].sum())} of {int(g['checkpoints'].sum())} later "
                "checkpoints reached 95% clean success on validation (lowest clean success per "
                "seed: " + ", ".join(_pct(x) for x in g["min_clean"]) + "), so the promoted "
                "model is the baseline itself."
            )
            same = _matches_baseline(results, variant)
            if same:
                text += f" In the fault suite it matches the baseline in all {same} episodes."
        else:
            gains = sum(g["best_robust"] > start)
            text = (
                f"{name}: on the validation set, {gains} of {len(g)} seeds raised the robustness "
                f"score above the starting (baseline) value of {_pct1(start)}: "
                + ", ".join(
                    f"{_pct1(r['best_robust'])} (seed {r['seed']}, step {int(r['best_step'])})"
                    for _, r in g.iterrows()
                )
                + ". Fresh re-check: "
                + ", ".join(
                    f"{_pct1(r['fresh_robust'])} with clean success {_pct(r['fresh_clean'])}"
                    for _, r in g.iterrows()
                )
                + " (seeds "
                + ", ".join(str(s) for s in g["seed"])
                + "); landed in the lowest sensor-noise validation cell on the fresh seeds: "
                + ", ".join(_pct(x) for x in g["fresh_noise_landed"])
                + ". Lowest clean success during fine-tuning: "
                + ", ".join(_pct(x) for x in g["min_clean"])
                + "."
            )
        lines.append(f"- {text}")
        findings.append(text)
    return lines, findings


def v2_section(summary: pd.DataFrame | None, results: Path) -> tuple[str, list[str]]:
    v2 = [
        a
        for a in ("fault_aware_v2", "fault_aware_v2_memory")
        if summary is not None and a in set(summary["agent"])
    ]
    if not v2:
        return PENDING.format(
            what="run round 3 (`train_fault_aware_v2.py`) and re-run `run_fault_suite.py`"
        ), []
    equivalent = baseline_equivalent_agents(results)
    agents = ["baseline", "fault_aware", "fault_aware_history", *v2]
    agents = [a for a in agents if a in set(summary["agent"])]
    lines = _comparison_table(summary, agents, equivalent)
    findings = []
    for agent in v2:
        if agent in equivalent:
            continue  # identical to the baseline: its tests are all "no difference" by construction
        sig = _significance(results, agent)
        if sig is None:
            continue
        better, worse = sig
        text = (
            f"{display_label(agent, equivalent)} vs baseline (landed rate, paired McNemar test, "
            f"Holm-corrected): significantly better in {_cells(len(better))}"
            + (f" ({_cells_text(better)})" if len(better) else "")
            + f", significantly worse in {len(worse)}"
            + (f" ({_cells_text(worse)})" if len(worse) else "")
            + "."
        )
        pooled = _pooled_text(results, agent)
        if pooled:
            text += f" Pooled (paired, unadjusted): {pooled}."
        lines += ["", f"- {text}"]
        findings.append(text)
    val_lines, val_findings = _validation_lines(results, equivalent)
    if val_lines:
        lines += ["", "Validation during fine-tuning:", "", *val_lines]
        findings += val_findings
    sel = results / "fault_aware_v2_selection.json"
    if sel.is_file():
        data = json.loads(sel.read_text(encoding="utf-8"))
        lines.append("")
        for name, info in data.get("agents", {}).items():
            lines.append(
                f"- Promoted {display_label(name, equivalent)}: seed {info['seed']}, checkpoint "
                f"from fine-tuning step {info.get('selected_step')}, robustness score "
                f"{_pct(info['final_robust_score'])} and clean success "
                f"{_pct(info['final_clean_success'])} on fresh validation seeds."
            )
    return (
        "\n".join(lines)
        + "\n\nSources: `results/fault_suite.csv`, `results/fault_comparisons.csv`, "
        "`results/fault_pooled_comparisons.csv`, `results/fault_aware_v2_validation.csv`, "
        "`results/fault_aware_v2_selection.json`.",
        findings,
    )


def filter_section(
    summary: pd.DataFrame | None, equivalent: set[str] | None = None
) -> tuple[str, list[str]]:
    if summary is None:
        return PENDING.format(what="run `run_fault_suite.py`"), []
    equivalent = equivalent or set()
    filtered = [a for a in dict.fromkeys(summary["agent"]) if a.endswith("+filter")]
    pairs = [(a.removesuffix("+filter"), a) for a in filtered]
    pairs = [(b, f) for b, f in pairs if b in set(summary["agent"])]
    skipped = [b for b, _ in pairs if b in equivalent]
    pairs = [(b, f) for b, f in pairs if b not in equivalent]
    if not pairs:
        return PENDING.format(what="run `run_fault_suite.py` with +filter agents"), []
    lines = ["Landed rate without → with the sensor filter (mean over severities 0.25–1.0):", ""]
    faulty = (
        summary[summary["severity"] > 0]
        .groupby(["agent", "fault"], sort=False)["landed_rate"]
        .mean()
    )
    cell = summary.set_index(["agent", "fault", "severity"])["landed_rate"]
    clean = summary[summary["severity"] == 0].groupby("agent").first()["success_rate"]
    for base, filt in pairs:
        cells = ", ".join(
            f"{label(f).lower()} {_pct(faulty[(base, f)])} → {_pct(faulty[(filt, f)])}"
            for f in dict.fromkeys(summary["fault"])
        )
        lines.append(
            f"- **{label(base)}**: {cells}; "
            f"clean success {_pct(clean[base])} → {_pct(clean[filt])}."
        )
    if skipped:
        lines += [
            "",
            "Not listed (promoted model = baseline, identical to the baseline row): "
            + ", ".join(display_label(b, equivalent) for b in skipped)
            + ".",
        ]
    findings = []
    noise = {a: faulty.get((a, "sensor_noise")) for pair in pairs for a in pair}
    best = max(pairs, key=lambda p: (noise[p[1]] or 0) - (noise[p[0]] or 0))
    low = min(s for s in summary["severity"].unique() if s > 0)
    others = [p for p in pairs if p != best]
    text = (
        f"The sensor filter helps {label(best[0]).lower()} most under sensor noise "
        f"(landed {_pct(noise[best[0]])} → {_pct(noise[best[1]])} mean over severities, "
        f"{_pct(cell[(best[0], 'sensor_noise', low)])} → "
        f"{_pct(cell[(best[1], 'sensor_noise', low)])} at severity {low:g})"
    )
    if others:
        text += "; for the others the change under sensor noise is " + ", ".join(
            f"{_pct(noise[b])} → {_pct(noise[f])} ({label(b)})" for b, f in others
        )
    findings.append(text + ".")
    return "\n".join(lines) + "\n\nSource: `results/fault_suite.csv`.", findings


def build_summary(results: Path) -> tuple[str, dict[str, Any]]:
    """Return the Markdown summary and a JSON-serialisable dict of key findings."""
    suite = _suite_summary(results)
    equivalent = baseline_equivalent_agents(results)
    sections = [
        ("Reference agents", *baselines_section(results)),
        ("DQN ablation (round 1)", *ablation_section(results)),
        ("Robustness of the baseline agent", *robustness_section(suite)),
        ("Fault-aware training v1 (round 2)", *fault_aware_section(suite, results)),
        ("Diagnosis: recoverable and unrecoverable faults", *analysis_section(results)),
        ("Fault-aware fine-tuning v2 (round 3)", *v2_section(suite, results)),
        ("Sensor filter", *filter_section(suite, equivalent)),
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
