"""End-to-end tests of the training loop: logs, checkpoints, skipping and resuming."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from lander.config import Config, load_config
from lander.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]


def tiny_config(tmp_path: Path, total_steps: int = 600, **extra: str) -> Config:
    overrides = [
        f"run_root={tmp_path.as_posix()}",
        f"train.total_steps={total_steps}",
        "train.eval_every=200",
        "train.eval_episodes=1",
        "train.final_eval_episodes=2",
        "train.progress_bar=false",
        "env.max_episode_steps=100",
        "agent.learning_starts=100",
        "agent.buffer_size=1000",
        "agent.batch_size=16",
        "agent.hidden_sizes=[16, 16]",
        "agent.target_update_interval=100",
    ] + [f"{k}={v}" for k, v in extra.items()]
    return load_config(ROOT / "configs" / "ablation" / "double_dueling.yaml", overrides)


def test_training_run_produces_logs_and_checkpoints(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path)
    result = Trainer(cfg).run()
    run = cfg.run_dir
    for name in ("config.yaml", "metrics.csv", "eval.csv", "best.pt", "last.pt", "final_eval.json"):
        assert (run / name).is_file(), name
    assert not (run / "resume.pt").exists()
    evals = pd.read_csv(run / "eval.csv")
    assert evals["step"].tolist() == [200, 400, 600]
    metrics = pd.read_csv(run / "metrics.csv")
    assert len(metrics) >= 6 and metrics["step"].is_monotonic_increasing
    assert result["final_episodes"] == 2 and result["variant"] == "double_dueling"
    ckpt = torch.load(run / "last.pt", weights_only=True)
    assert ckpt["metadata"]["arch"] == "dueling" and ckpt["metadata"]["train_steps"] == 600


def test_finished_run_is_skipped(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path, total_steps=200)
    first = Trainer(cfg).run()
    mtime = (cfg.run_dir / "last.pt").stat().st_mtime
    second = Trainer(cfg).run()
    assert first == second
    assert (cfg.run_dir / "last.pt").stat().st_mtime == mtime


def test_interrupted_run_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tiny_config(tmp_path, total_steps=600)
    trainer = Trainer(cfg)
    original = Trainer._evaluate
    calls = {"n": 0}

    def interrupt_after_second_eval(self: Trainer) -> None:
        original(self)
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(Trainer, "_evaluate", interrupt_after_second_eval)
    with pytest.raises(KeyboardInterrupt):
        trainer.run()
    monkeypatch.setattr(Trainer, "_evaluate", original)
    assert (cfg.run_dir / "resume.pt").is_file()
    assert not (cfg.run_dir / "final_eval.json").exists()

    resumed = Trainer(tiny_config(tmp_path, total_steps=600))
    result = resumed.run()
    assert result["total_steps"] == 600
    evals = pd.read_csv(cfg.run_dir / "eval.csv")
    assert evals["step"].tolist() == [200, 400, 600]  # no duplicated rows after resuming
    final = json.loads((cfg.run_dir / "final_eval.json").read_text())
    assert final["final_episodes"] == 2


def test_resume_with_changed_config_is_refused(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path, total_steps=600)
    run = cfg.run_dir
    run.mkdir(parents=True)
    (run / "resume.pt").write_bytes(b"x")
    from lander.config import save_config

    save_config(cfg, run / "config.yaml")
    changed = tiny_config(tmp_path, total_steps=600, **{"agent.learning_rate": "0.1"})
    with pytest.raises(RuntimeError, match="different configuration"):
        Trainer(changed).run()


def test_force_restarts(tmp_path: Path) -> None:
    cfg = tiny_config(tmp_path, total_steps=200)
    Trainer(cfg).run()
    (cfg.run_dir / "marker.txt").write_text("keep")
    Trainer(cfg, force=True).run()
    assert (cfg.run_dir / "final_eval.json").is_file()
    assert (cfg.run_dir / "marker.txt").is_file()  # only known run files are deleted
