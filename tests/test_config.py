"""Tests for the configuration system."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from lander.config import (
    AgentConfig,
    Config,
    ConfigError,
    add_config_arguments,
    apply_overrides,
    config_from_args,
    deep_merge,
    load_config,
    load_yaml,
    save_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_base_yaml_matches_dataclass_defaults() -> None:
    """configs/base.yaml spells out exactly the dataclass defaults."""
    assert load_config(CONFIGS / "base.yaml") == Config()


def test_base_hyperparameters() -> None:
    cfg = load_config(CONFIGS / "base.yaml")
    assert cfg.agent.learning_rate == pytest.approx(6.3e-4)
    assert cfg.agent.hidden_sizes == [256, 256]
    assert cfg.train.total_steps == 500_000
    assert cfg.env.id == "LunarLander-v3"


@pytest.mark.parametrize(
    ("name", "double", "dueling"),
    [
        ("dqn", False, False),
        ("double", True, False),
        ("dueling", False, True),
        ("double_dueling", True, True),
    ],
)
def test_ablation_configs_extend_base(name: str, double: bool, dueling: bool) -> None:
    cfg = load_config(CONFIGS / "ablation" / f"{name}.yaml")
    assert cfg.variant == name
    assert cfg.experiment == "ablation"
    assert (cfg.agent.double, cfg.agent.dueling) == (double, dueling)
    assert cfg.agent.batch_size == 128  # inherited from base.yaml


def test_quick_profile_merges_after_experiment_config() -> None:
    cfg = load_config([CONFIGS / "ablation" / "dueling.yaml", CONFIGS / "quick.yaml"])
    assert cfg.train.total_steps == 200_000
    assert cfg.agent.dueling is True


def test_deep_merge_is_recursive_and_does_not_mutate() -> None:
    base = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    update = {"a": {"y": 3}, "b": [9]}
    merged = deep_merge(base, update)
    assert merged == {"a": {"x": 1, "y": 3}, "b": [9]}
    assert base == {"a": {"x": 1, "y": 2}, "b": [1, 2]}


def test_extends_chain_and_cycle(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "seed: 1\nagent: {gamma: 0.9, batch_size: 32}\n")
    write(tmp_path / "sub" / "b.yaml", "extends: ../a.yaml\nagent: {gamma: 0.95}\n")
    data = load_yaml(tmp_path / "sub" / "b.yaml")
    assert data == {"seed": 1, "agent": {"gamma": 0.95, "batch_size": 32}}

    write(tmp_path / "c1.yaml", "extends: c2.yaml\n")
    write(tmp_path / "c2.yaml", "extends: c1.yaml\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_yaml(tmp_path / "c1.yaml")


def test_cli_style_overrides_are_typed() -> None:
    cfg = load_config(
        CONFIGS / "base.yaml",
        [
            "agent.learning_rate=1e-3",  # PyYAML reads this as a string -> coerced to float
            "agent.hidden_sizes=[64, 64]",
            "agent.double=true",
            "train.total_steps=1000",
            "env.max_episode_steps=300",
            "seed=7",
        ],
    )
    assert cfg.agent.learning_rate == pytest.approx(1e-3)
    assert isinstance(cfg.agent.learning_rate, float)
    assert cfg.agent.hidden_sizes == [64, 64]
    assert cfg.agent.double is True
    assert cfg.train.total_steps == 1000
    assert cfg.env.max_episode_steps == 300
    assert cfg.seed == 7


def test_override_creates_nested_keys() -> None:
    assert apply_overrides({}, ["env.faults.type=noise"]) == {"env": {"faults": {"type": "noise"}}}


@pytest.mark.parametrize(
    "override",
    ["agent.learnin_rate=0.1", "unknown=1", "agent.double=maybe", "train.total_steps=1.5"],
)
def test_invalid_values_raise(override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(CONFIGS / "base.yaml", [override])


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_save_and_reload_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS / "ablation" / "double.yaml", ["seed=3"])
    save_config(cfg, tmp_path / "config.yaml")
    assert load_config(tmp_path / "config.yaml") == cfg


def test_run_dir_layout() -> None:
    cfg = load_config(CONFIGS / "ablation" / "dueling.yaml", ["seed=2"])
    assert cfg.run_dir == Path("runs") / "ablation" / "dueling" / "seed_2"


def test_argparse_integration() -> None:
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args = parser.parse_args(
        [
            "--config",
            str(CONFIGS / "ablation" / "dqn.yaml"),
            "--config",
            str(CONFIGS / "quick.yaml"),
            "--seed",
            "4",
            "--set",
            "agent.batch_size=64",
        ]
    )
    cfg = config_from_args(args)
    assert (cfg.seed, cfg.train.total_steps, cfg.agent.batch_size) == (4, 200_000, 64)


def test_dataclass_defaults_are_independent() -> None:
    a, b = AgentConfig(), AgentConfig()
    a.hidden_sizes.append(1)
    assert b.hidden_sizes == [256, 256]
