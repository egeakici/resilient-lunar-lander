"""Consistent matplotlib style for every figure in ``results/``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: scripts only write files

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

DPI = 150
SOLVED_LINE = 200.0

# Fixed colours so that an agent/variant has the same colour in every figure.
COLORS = {
    "dqn": "#4C72B0",
    "double": "#DD8452",
    "dueling": "#55A868",
    "double_dueling": "#C44E52",
    "random": "#8C8C8C",
    "heuristic": "#937860",
    "baseline": "#4C72B0",
    "fault_aware": "#DD8452",
    "fault_aware_history": "#55A868",
    "fault_aware_v2": "#8172B3",
    "fault_aware_v2_memory": "#C44E52",
    "fault_aware_v2_double": "#DA8BC3",
    "fault_aware_v2_memory_double": "#CCB974",
}
FALLBACK_COLORS = ["#8172B3", "#DA8BC3", "#CCB974", "#64B5CD"]

LABELS = {
    "dqn": "DQN",
    "double": "Double DQN",
    "dueling": "Dueling DQN",
    "double_dueling": "Double + Dueling DQN",
    "random": "Random",
    "heuristic": "Heuristic",
    "baseline": "A: baseline (no faults)",
    "fault_aware": "B: fault-aware",
    "fault_aware_history": "C: fault-aware + history",
    "fault_aware_v2": "D: v2 fine-tuned",
    "fault_aware_v2_memory": "E: v2 + memory",
    "fault_aware_v2_double": "D': v2 fine-tuned (Double)",
    "fault_aware_v2_memory_double": "E': v2 + memory (Double)",
    "side_engine": "Side-engine failure",
    "main_sputter": "Main-engine sputter",
    "sensor_noise": "Sensor noise",
    "sensor_delay": "Sensor delay",
}


def setup_style() -> None:
    """Apply the project style."""
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 4.2),
            "figure.dpi": 100,
            "figure.constrained_layout.use": True,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "font.family": "sans-serif",
        }
    )


ORDER = [
    "random",
    "heuristic",
    "dqn",
    "double",
    "dueling",
    "double_dueling",
    "baseline",
    "fault_aware",
    "fault_aware_history",
    "fault_aware_v2",
    "fault_aware_v2_memory",
    "fault_aware_v2_double",
    "fault_aware_v2_memory_double",
]
FILTER_SUFFIX = "+filter"


def base_name(name: str) -> str:
    """Agent name without a ``+filter`` suffix."""
    return name.removesuffix(FILTER_SUFFIX)


def is_filtered(name: str) -> bool:
    """Whether an agent name denotes a network/controller behind a sensor filter."""
    return name.endswith(FILTER_SUFFIX)


def linestyle(name: str) -> str:
    """Filtered agents are drawn dashed in the colour of their unfiltered version."""
    return "--" if is_filtered(name) else "-"


def ordered(names: object) -> list[str]:
    """Unique names in canonical order (unknown names last, in their original order).

    A ``+filter`` agent follows its unfiltered version.
    """
    unique = list(dict.fromkeys(names))

    def key(n: str) -> tuple[int, int, int]:
        b = base_name(n)
        return (ORDER.index(b) if b in ORDER else len(ORDER), int(is_filtered(n)), unique.index(n))

    return sorted(unique, key=key)


def color(name: str, index: int = 0) -> str:
    """Colour of an agent/variant (stable across figures; filtered = same colour)."""
    return COLORS.get(base_name(name), FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def label(name: str) -> str:
    """Human-readable label of an agent/variant/fault."""
    if is_filtered(name):
        return f"{LABELS.get(base_name(name), base_name(name))} + filter"
    return LABELS.get(name, name)


def save(fig: Figure, path: str | Path) -> Path:
    """Save a figure as PNG and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
