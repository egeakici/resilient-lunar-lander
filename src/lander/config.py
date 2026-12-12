"""Configuration system: typed dataclass configs, YAML loading with inheritance, CLI overrides.

A configuration is resolved in three layers, later layers winning:

1. dataclass defaults (mirroring ``configs/base.yaml``),
2. one or more YAML files, merged in the order given. A YAML file may contain an
   ``extends`` key (a path or a list of paths, relative to that file) whose contents are
   merged first, so ``configs/ablation/dqn.yaml`` only states what differs from the base,
3. ``--set key.sub=value`` command-line overrides (values are parsed as YAML).

Unknown keys raise :class:`ConfigError`, so typos never pass silently.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

DEFAULT_CONFIG = "configs/base.yaml"


class ConfigError(ValueError):
    """Raised for invalid configuration files, keys or values."""


# --------------------------------------------------------------------------------------
# Dataclass schema
# --------------------------------------------------------------------------------------


FAULT_TYPES = ("side_engine", "main_sputter", "sensor_noise", "sensor_delay")


@dataclass
class FaultConfig:
    """Fault-injection settings (see ``lander.envs.faults``).

    ``type`` is ``none``, one of :data:`FAULT_TYPES`, or ``random`` (``RandomFaults``: a new
    fault type and severity are sampled at every reset).
    """

    type: str = "none"
    severity: float = 1.0  # in [0, 1]; ignored by ``random``
    onset_min: int = 0  # the fault activates at a step sampled from [onset_min, onset_max]
    onset_max: int = 150
    side: str = "random"  # side_engine only: left | right | random (sampled per episode)
    max_sigma: float = 0.5  # sensor_noise: sigma = severity * max_sigma
    max_delay: int = 10  # sensor_delay: k = round(severity * max_delay)
    max_sputter: float = 0.8  # main_sputter: p = severity * max_sputter
    p_none: float = 0.3  # random only: probability of a fault-free episode
    random_types: list[str] = field(default_factory=lambda: list(FAULT_TYPES))
    severity_min: float = 0.25  # random only: severity ~ U[severity_min, severity_max]
    severity_max: float = 1.0
    # random only: per-type upper severity limits, e.g. {main_sputter: 0.5} (missing = 1.0)
    severity_caps: dict[str, float] = field(default_factory=dict)
    # random only: curriculum. If set, the upper severity of every type rises linearly from
    # curriculum_start to its cap over the first curriculum_fraction of training (the trainer
    # reports progress); None = no curriculum.
    curriculum_start: float | None = None
    curriculum_fraction: float = 0.5


@dataclass
class EnvConfig:
    """Environment settings."""

    id: str = "LunarLander-v3"
    max_episode_steps: int | None = None  # None keeps Gymnasium's default (1000)
    obs_stack: int = 1  # >1 enables the ObservationHistory wrapper
    # Also feed one-hot encodings of the last obs_stack actions (ObservationActionHistory).
    action_history: bool = False
    # Exponential moving average on the 6 continuous observation dims (ObservationFilter):
    # y_t = alpha * x_t + (1 - alpha) * y_(t-1). None = no filter.
    filter_alpha: float | None = None
    faults: FaultConfig = field(default_factory=FaultConfig)


@dataclass
class AgentConfig:
    """DQN agent hyperparameters."""

    double: bool = False
    dueling: bool = False
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    learning_rate: float = 6.3e-4
    gamma: float = 0.99
    buffer_size: int = 100_000
    batch_size: int = 128
    learning_starts: int = 10_000
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    tau: float = 1.0  # 1.0 = hard copy every target_update_interval steps; <1 = Polyak update
    max_grad_norm: float = 10.0
    eps_initial: float = 1.0
    eps_final: float = 0.05
    exploration_fraction: float = 0.12
    # Learning-rate multiplier for the input layer's weights. A stacked input repeats nearly
    # the same values k times, so Adam's per-weight steps add up to a ~k times larger change of
    # the first layer's output; 1 / k keeps it comparable to a single-observation network.
    input_lr_scale: float = 1.0


@dataclass
class ValidationConfig:
    """Fixed validation set for robust checkpoint selection (``train.selection: robust``).

    Cells are ``"<fault>:<severity>"`` strings; every cell uses the same episode seeds
    ``seed_base, seed_base + 1, ...`` (disjoint from the fault suite's 3,000,000+).
    """

    seed_base: int = 4_000_000
    clean_episodes: int = 50
    episodes_per_cell: int = 30
    cells: list[str] = field(default_factory=list)
    min_clean_success: float = 0.95  # a checkpoint is only eligible above this clean success
    onset_min: int = 0
    onset_max: int = 150


@dataclass
class TrainConfig:
    """Training-loop settings."""

    total_steps: int = 500_000
    eval_every: int = 10_000
    eval_episodes: int = 10
    eval_seed: int = 1_000_000  # base seed of the evaluation episodes (disjoint from training)
    final_eval_episodes: int = 100
    progress_bar: bool = True
    torch_threads: int = 1  # small MLPs: one thread per process is fastest and avoids contention
    # Fine-tuning: initialise online and target networks from this checkpoint (None = scratch).
    init_from: str | None = None
    # Checkpoint selection: "return" (best periodic eval mean return) or "robust" (validation
    # robustness score, see lander.training.validation).
    selection: str = "return"
    validation: ValidationConfig = field(default_factory=ValidationConfig)


@dataclass
class LoggingConfig:
    """Logging settings."""

    tensorboard: bool = False


@dataclass
class Config:
    """Top-level experiment configuration."""

    experiment: str = "default"
    variant: str = "dqn"
    seed: int = 0
    device: str = "cpu"  # cpu | cuda | mps | auto (best available)
    run_root: str = "runs"
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @property
    def run_dir(self) -> Path:
        """Directory of this run: ``<run_root>/<experiment>/<variant>/seed_<seed>``."""
        return Path(self.run_root) / self.experiment / self.variant / f"seed_{self.seed}"

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a plain nested dictionary."""
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------------------
# Dict <-> dataclass conversion with type checking
# --------------------------------------------------------------------------------------


def _coerce(value: Any, tp: Any, path: str) -> Any:
    """Convert ``value`` to type ``tp`` (or raise ConfigError)."""
    if tp is Any:
        return value
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"'{path}' must be a mapping, got {type(value).__name__}")
        return from_dict(tp, value, _path=path)

    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        errors = []
        for arg in non_none:
            try:
                return _coerce(value, arg, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError("; ".join(errors))
    if origin is list:
        (inner,) = get_args(tp) or (Any,)
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"'{path}' must be a list, got {type(value).__name__}")
        return [_coerce(v, inner, f"{path}[{i}]") for i, v in enumerate(value)]
    if origin is dict or tp is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"'{path}' must be a mapping, got {type(value).__name__}")
        return copy.deepcopy(value)

    if tp is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"'{path}' must be a boolean, got {value!r}")
    if tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                as_float = float(value)
            except ValueError:
                pass
            else:
                if as_float.is_integer():
                    return int(as_float)
        raise ConfigError(f"'{path}' must be an integer, got {value!r}")
    if tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):  # PyYAML reads e.g. "1e-3" as a string
            try:
                return float(value)
            except ValueError:
                pass
        raise ConfigError(f"'{path}' must be a number, got {value!r}")
    if tp is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"'{path}' must be a string, got {value!r}")
    return value


def from_dict(cls: type, data: dict[str, Any], _path: str = "") -> Any:
    """Build dataclass ``cls`` from a (possibly partial) nested dictionary.

    Missing keys take the dataclass default. Unknown keys raise :class:`ConfigError`.
    """
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        where = f" in '{_path}'" if _path else ""
        raise ConfigError(f"Unknown config key(s) {unknown}{where}. Valid keys: {sorted(names)}")
    kwargs = {
        key: _coerce(value, hints[key], f"{_path}.{key}" if _path else key)
        for key, value in data.items()
    }
    return cls(**kwargs)


# --------------------------------------------------------------------------------------
# YAML loading, merging and overrides
# --------------------------------------------------------------------------------------


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``update`` into a copy of ``base``. Lists and scalars are replaced."""
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: str | Path, _stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML config file, resolving its ``extends`` chain."""
    path = Path(path).resolve()
    if path in _stack:
        chain = " -> ".join(str(p) for p in (*_stack, path))
        raise ConfigError(f"Circular 'extends' chain: {chain}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping")

    parents = data.pop("extends", None) or []
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, load_yaml(path.parent / parent, (*_stack, path)))
    return deep_merge(merged, data)


def parse_override(text: str) -> tuple[list[str], Any]:
    """Parse ``"a.b.c=value"`` into (``["a", "b", "c"]``, parsed value)."""
    if "=" not in text:
        raise ConfigError(f"Override must look like key=value, got {text!r}")
    key, raw = text.split("=", 1)
    keys = [k for k in key.strip().split(".") if k]
    if not keys:
        raise ConfigError(f"Empty key in override {text!r}")
    return keys, yaml.safe_load(raw) if raw.strip() else None


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.sub=value`` overrides to a copy of ``data``."""
    result = copy.deepcopy(data)
    for text in overrides:
        keys, value = parse_override(text)
        node = result
        for key in keys[:-1]:
            child = node.setdefault(key, {})
            if not isinstance(child, dict):
                raise ConfigError(f"Cannot set {'.'.join(keys)}: '{key}' is not a mapping")
            node = child
        node[keys[-1]] = value
    return result


def load_config(
    paths: str | Path | list[str | Path] | None = None,
    overrides: list[str] | None = None,
) -> Config:
    """Resolve a :class:`Config` from YAML files (merged in order) and ``key=value`` overrides."""
    if paths is None:
        paths = []
    elif isinstance(paths, (str, Path)):
        paths = [paths]
    merged: dict[str, Any] = {}
    for path in paths:
        merged = deep_merge(merged, load_yaml(path))
    merged = apply_overrides(merged, overrides or [])
    return from_dict(Config, merged)


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the fully resolved configuration to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Command-line helpers
# --------------------------------------------------------------------------------------


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--config``, ``--seed`` and ``--set`` arguments to a parser."""
    parser.add_argument(
        "--config",
        action="append",
        default=None,
        metavar="PATH",
        help=f"YAML config file; repeat to merge several in order (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides config).")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set agent.learning_rate=1e-3 (repeatable).",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    """Resolve a :class:`Config` from arguments added by :func:`add_config_arguments`."""
    overrides = list(args.overrides)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    return load_config(args.config or [DEFAULT_CONFIG], overrides)
