"""DQN training loop with periodic evaluation, checkpointing, logging and resuming.

Files written to ``cfg.run_dir`` (``runs/<experiment>/<variant>/seed_<n>/``):

* ``config.yaml``      -- the fully resolved configuration,
* ``metrics.csv``      -- one row per training episode,
* ``eval.csv``         -- one row per periodic greedy evaluation,
* ``best.pt``          -- checkpoint with the best mean evaluation return,
* ``last.pt``          -- checkpoint at the end of training,
* ``resume.pt``        -- full training state (deleted when the run finishes),
* ``final_eval.json``  -- 100-episode evaluation of ``best.pt``; its presence marks the run
  as finished, so re-running the same command skips it.

Resuming restores networks, optimizer, replay buffer and RNG states from the last
evaluation point and starts a fresh episode, so a resumed run is statistically equivalent to
an uninterrupted one but not bit-identical.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

from lander.agents.dqn import DQNAgent
from lander.config import Config, save_config
from lander.envs.factory import make_env
from lander.evaluation.evaluate import evaluate_agent, summarize
from lander.utils.device import resolve_device
from lander.utils.logging import CSVLogger, make_tensorboard_writer, truncate_csv
from lander.utils.seeding import derive_seed, episode_seeds, set_global_seed

SOLVED_THRESHOLD = 200.0
FINAL_EVAL_SEED_OFFSET = 100_000  # final-eval seeds are disjoint from periodic-eval seeds
PROGRESS_EVERY = 250  # env steps between progress-bar refreshes
RUN_FILES = (
    "config.yaml",
    "metrics.csv",
    "eval.csv",
    "best.pt",
    "last.pt",
    "resume.pt",
    "final_eval.json",
)

METRICS_FIELDS = [
    "step",
    "episode",
    "return",
    "length",
    "epsilon",
    "loss",
    "landed",
    "crashed",
    "fault_type",
    "sps",
    "wall_time",
]
EVAL_FIELDS = [
    "step",
    "mean_return",
    "std_return",
    "success_rate",
    "landed_rate",
    "crashed_rate",
    "mean_length",
    "epsilon",
    "wall_time",
]


def final_eval_seeds(cfg: Config) -> list[int]:
    """Seeds of the final evaluation episodes."""
    return episode_seeds(
        cfg.train.eval_seed + FINAL_EVAL_SEED_OFFSET, cfg.train.final_eval_episodes
    )


def _comparable(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Config without fields that may change between a run and its resumption."""
    d = json.loads(json.dumps(cfg_dict))
    d.get("train", {}).pop("progress_bar", None)
    d.pop("device", None)
    return d


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def steps_to_threshold(eval_csv: Path, threshold: float = SOLVED_THRESHOLD) -> int | None:
    """First evaluation step whose mean return reaches ``threshold`` (``None`` if never)."""
    import pandas as pd

    if not eval_csv.is_file():
        return None
    df = pd.read_csv(eval_csv)
    hit = df[df["mean_return"] >= threshold]
    return None if hit.empty else int(hit["step"].iloc[0])


class Trainer:
    """Train a :class:`DQNAgent` according to a :class:`Config`.

    Args:
        cfg: Resolved configuration.
        tqdm_position: Line of the progress bar (for parallel runs).
        force: Delete an existing run directory and start from scratch.
    """

    def __init__(self, cfg: Config, tqdm_position: int | None = None, force: bool = False):
        self.cfg = cfg
        self.run_dir = cfg.run_dir
        self.tqdm_position = tqdm_position
        self.force = force

    @property
    def is_finished(self) -> bool:
        return (self.run_dir / "final_eval.json").is_file()

    # ------------------------------------------------------------------ public API

    def run(self) -> dict[str, Any]:
        """Train (or resume, or skip a finished run) and return the final evaluation summary."""
        if self.force and self.run_dir.exists():
            for name in RUN_FILES:
                (self.run_dir / name).unlink(missing_ok=True)
        if self.is_finished:
            tqdm.write(f"[skip] {self.run_dir} is already finished")
            return json.loads((self.run_dir / "final_eval.json").read_text(encoding="utf-8"))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._check_config_compatible()
        save_config(self.cfg, self.run_dir / "config.yaml")

        torch.set_num_threads(max(1, self.cfg.train.torch_threads))
        self.device = resolve_device(self.cfg.device)
        set_global_seed(self.cfg.seed)
        self._setup()
        try:
            if self.step < self.cfg.train.total_steps:
                self._train()
        except KeyboardInterrupt:
            self._save_resume()
            self._close()
            tqdm.write(
                f"[interrupted] state saved to {self.run_dir / 'resume.pt'}; "
                "run the same command again to resume"
            )
            raise
        self._close()
        return self._final_evaluation()

    # ------------------------------------------------------------------ setup

    def _check_config_compatible(self) -> None:
        saved = self.run_dir / "config.yaml"
        if not (self.run_dir / "resume.pt").is_file() or not saved.is_file():
            return
        old = yaml.safe_load(saved.read_text(encoding="utf-8"))
        if _comparable(old) != _comparable(self.cfg.to_dict()):
            raise RuntimeError(
                f"{self.run_dir} contains a partial run with a different configuration. "
                "Use --force to start over, or restore the original settings to resume."
            )

    def _setup(self) -> None:
        cfg = self.cfg
        self.env = make_env(cfg.env)
        self.eval_env = make_env(cfg.env)
        obs_dim = int(np.prod(self.env.observation_space.shape))
        n_actions = int(self.env.action_space.n)
        self.agent = DQNAgent(
            obs_dim,
            n_actions,
            cfg.agent,
            cfg.train.total_steps,
            self.device,
            seed=cfg.seed,
            obs_stack=cfg.env.obs_stack,
            variant=cfg.variant,
        )
        self.train_seed_base = derive_seed(cfg.seed, "train_env")
        self.eval_seeds = episode_seeds(cfg.train.eval_seed, cfg.train.eval_episodes)

        self.step = 0
        self.episode = 0
        self.best_eval = -np.inf
        self.last_eval: float | None = None
        self.elapsed = 0.0  # wall-clock seconds of training, accumulated across resumes

        resume = self.run_dir / "resume.pt"
        append = False
        if resume.is_file():
            state = torch.load(resume, map_location=self.device, weights_only=False)
            self.agent.load_training_state(state["agent"])
            self.step = state["step"]
            self.episode = state["episode"]
            self.best_eval = state["best_eval"]
            self.last_eval = state["last_eval"]
            self.elapsed = state["elapsed"]
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
            for name in ("metrics.csv", "eval.csv"):
                truncate_csv(self.run_dir / name, "step", self.step)
            append = True
            tqdm.write(f"[resume] {self.run_dir} from step {self.step:,}")

        self.metrics_log = CSVLogger(self.run_dir / "metrics.csv", METRICS_FIELDS, append=append)
        self.eval_log = CSVLogger(self.run_dir / "eval.csv", EVAL_FIELDS, append=append)
        self.tb = make_tensorboard_writer(self.run_dir / "tb") if cfg.logging.tensorboard else None

    def _close(self) -> None:
        for log in (self.metrics_log, self.eval_log):
            log.close()
        if self.tb is not None:
            self.tb.close()
        self.env.close()
        self.eval_env.close()

    # ------------------------------------------------------------------ training

    def _train(self) -> None:
        cfg = self.cfg
        total = cfg.train.total_steps
        bar = tqdm(
            total=total,
            initial=self.step,
            desc=f"{cfg.experiment}/{cfg.variant}/s{cfg.seed}",
            position=self.tqdm_position,
            unit="step",
            dynamic_ncols=True,
            leave=True,
            disable=not cfg.train.progress_bar,
            smoothing=0.05,
        )
        recent_returns: deque[float] = deque(maxlen=20)
        episode_losses: list[float] = []
        obs, _ = self.env.reset(seed=self.train_seed_base + self.episode)
        t_start = time.perf_counter()
        t_chunk, chunk_start_step = t_start, self.step
        sps = 0.0

        while self.step < total:
            action = self.agent.act(obs, explore=True)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            loss = self.agent.observe(obs, action, float(reward), next_obs, terminated)
            self.step = self.agent.train_steps
            if loss is not None:
                episode_losses.append(loss)
            obs = next_obs

            if terminated or truncated:
                ep = info["episode"]
                recent_returns.append(ep["return"])
                self.metrics_log.log(
                    {
                        "step": self.step,
                        "episode": self.episode,
                        "return": round(ep["return"], 3),
                        "length": ep["length"],
                        "epsilon": round(self.agent.epsilon(self.step), 4),
                        "loss": round(float(np.mean(episode_losses)), 5) if episode_losses else "",
                        "landed": int(ep["landed"]),
                        "crashed": int(ep["crashed"]),
                        "fault_type": info.get("fault_type", "none"),
                        "sps": round(sps, 1),
                        "wall_time": round(self.elapsed + time.perf_counter() - t_start, 1),
                    }
                )
                if self.tb is not None:
                    self.tb.add_scalar("train/episode_return", ep["return"], self.step)
                episode_losses = []
                self.episode += 1
                obs, _ = self.env.reset(seed=self.train_seed_base + self.episode)

            if self.step % PROGRESS_EVERY == 0 or self.step == total:
                now = time.perf_counter()
                sps = (self.step - chunk_start_step) / max(now - t_chunk, 1e-9)
                t_chunk, chunk_start_step = now, self.step
                bar.update(self.step - bar.n)
                bar.set_postfix(
                    ret=f"{np.mean(recent_returns):.0f}" if recent_returns else "-",
                    eval=f"{self.last_eval:.0f}" if self.last_eval is not None else "-",
                    best=f"{self.best_eval:.0f}" if np.isfinite(self.best_eval) else "-",
                    eps=f"{self.agent.epsilon(self.step):.2f}",
                    sps=f"{sps:.0f}",
                    refresh=False,
                )

            if self.step % cfg.train.eval_every == 0 or self.step == total:
                self.elapsed += time.perf_counter() - t_start
                t_start = time.perf_counter()
                self._evaluate()
                bar.set_postfix(
                    ret=f"{np.mean(recent_returns):.0f}" if recent_returns else "-",
                    eval=f"{self.last_eval:.0f}",
                    best=f"{self.best_eval:.0f}",
                    eps=f"{self.agent.epsilon(self.step):.2f}",
                    sps=f"{sps:.0f}",
                )
                if self.step < total:
                    self._save_resume()

        self.elapsed += time.perf_counter() - t_start
        bar.close()
        self.agent.save(self.run_dir / "last.pt", self._checkpoint_extra())

    def _evaluate(self) -> None:
        records = evaluate_agent(self.agent, self.eval_env, self.eval_seeds)
        stats = summarize(records)
        self.last_eval = stats["mean_return"]
        self.eval_log.log(
            {
                "step": self.step,
                "mean_return": round(stats["mean_return"], 3),
                "std_return": round(stats["std_return"], 3),
                "success_rate": stats["success_rate"],
                "landed_rate": stats["landed_rate"],
                "crashed_rate": stats["crashed_rate"],
                "mean_length": stats["mean_length"],
                "epsilon": round(self.agent.epsilon(self.step), 4),
                "wall_time": round(self.elapsed, 1),
            }
        )
        if self.tb is not None:
            self.tb.add_scalar("eval/mean_return", stats["mean_return"], self.step)
        if stats["mean_return"] > self.best_eval:
            self.best_eval = stats["mean_return"]
            self.agent.save(self.run_dir / "best.pt", self._checkpoint_extra())

    def _checkpoint_extra(self) -> dict[str, Any]:
        cfg = self.cfg
        return {
            "experiment": cfg.experiment,
            "seed": cfg.seed,
            "env_id": cfg.env.id,
            "train_fault_type": cfg.env.faults.type,
        }

    def _save_resume(self) -> None:
        _atomic_torch_save(
            {
                "agent": self.agent.training_state(),
                "step": self.step,
                "episode": self.episode,
                "best_eval": self.best_eval,
                "last_eval": self.last_eval,
                "elapsed": self.elapsed,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
            },
            self.run_dir / "resume.pt",
        )

    # ------------------------------------------------------------------ final evaluation

    def _final_evaluation(self) -> dict[str, Any]:
        cfg = self.cfg
        ckpt = self.run_dir / "best.pt"
        if not ckpt.is_file():
            ckpt = self.run_dir / "last.pt"
        agent = DQNAgent.load(ckpt, device=self.device)
        env = make_env(cfg.env)
        # A separate bar would collide with the other workers' bars in parallel runs.
        records = evaluate_agent(
            agent,
            env,
            final_eval_seeds(cfg),
            progress=cfg.train.progress_bar and self.tqdm_position is None,
            desc=f"final eval {cfg.variant}/s{cfg.seed}",
        )
        env.close()
        stats = summarize(records)
        result = {
            "experiment": cfg.experiment,
            "variant": cfg.variant,
            "seed": cfg.seed,
            "checkpoint": ckpt.name,
            "total_steps": cfg.train.total_steps,
            "wall_time_sec": round(self.elapsed, 1),
            "best_periodic_eval": float(self.best_eval) if np.isfinite(self.best_eval) else None,
            "steps_to_200": steps_to_threshold(self.run_dir / "eval.csv"),
            "solved": stats["mean_return"] >= SOLVED_THRESHOLD,
            **{f"final_{k}": v for k, v in stats.items()},
        }
        (self.run_dir / "final_eval.json").write_text(json.dumps(result, indent=2), "utf-8")
        (self.run_dir / "resume.pt").unlink(missing_ok=True)
        tqdm.write(
            f"[done] {cfg.experiment}/{cfg.variant}/s{cfg.seed}: final mean return "
            f"{stats['mean_return']:.1f} over {stats['episodes']} episodes "
            f"(success {stats['success_rate']:.0%}, solved={result['solved']})"
        )
        return result


def copy_checkpoint(src: Path, dst: Path) -> None:
    """Copy a checkpoint, creating the destination folder."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
