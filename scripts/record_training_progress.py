"""Train an isolated baseline demonstration and record three fixed-seed MP4 episodes.

Run from any directory with the project's declared dependencies installed::

    python scripts/record_training_progress.py --check-only
    python scripts/record_training_progress.py

The existing Trainer, DQN agent, configuration, reward and evaluations are reused unchanged.
Only an additional exact-step checkpoint is saved before the normal periodic evaluation.
No checkpoint is selected by its performance. The default output directory must be new.
Use --resume only for an interrupted run created by this script, or --record-only to finish
recording its already saved checkpoints. Existing completed videos are never overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

STAGES = {"early": 10_000, "middle": 250_000, "final": 500_000}
FPS = 25
FRAME_SKIP = 2
MAX_BYTES = 10_000_000
RULE = "One clean greedy episode per checkpoint; the same fixed seed; no retries or selection."


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def runtime_info() -> dict[str, Any]:
    import imageio_ffmpeg
    from gymnasium.envs.box2d import lunar_lander

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
    )
    if "libx264" not in encoders.stdout:
        raise RuntimeError("The installed FFmpeg does not provide the libx264 encoder.")
    source = Path(inspect.getfile(lunar_lander))
    distributions = (
        "gymnasium", "torch", "numpy", "PyYAML", "pandas", "matplotlib", "imageio",
        "imageio-ffmpeg", "Pillow", "pygame-ce", "pygame", "Box2D", "box2d-py", "tqdm",
    )
    packages: dict[str, str | None] = {}
    for name in distributions:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None  # Gymnasium versions use alternative Box2D/pygame packages.
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "gymnasium_reward_source_sha256": digest(source),
        "ffmpeg_version": imageio_ffmpeg.get_ffmpeg_version(),
    }


def source_hashes() -> dict[str, str]:
    paths = [PROJECT_ROOT / "configs/base.yaml", PROJECT_ROOT / "configs/ablation/dqn.yaml"]
    paths.extend(sorted((PROJECT_ROOT / "src/lander").rglob("*.py")))
    return {display_path(path): digest(path) for path in paths}


def train(cfg: Any, run_id: str, allow_resume: bool) -> None:
    from lander.training.trainer import Trainer

    class ProgressTrainer(Trainer):
        """Add checkpoint snapshots without changing the existing training operations."""

        def _evaluate(self) -> None:
            if self.step in STAGES.values():
                checkpoint = self.run_dir / "progress_checkpoints" / f"step_{self.step:06d}.pt"
                if checkpoint.exists():
                    if not allow_resume:
                        raise FileExistsError(f"Refusing to overwrite {checkpoint}")
                    import torch

                    old = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    meta = old["metadata"]
                    if meta.get("demonstration_run_id") != run_id:
                        raise RuntimeError("The existing checkpoint belongs to another run.")
                    if meta["train_steps"] != self.step:
                        raise RuntimeError("The existing checkpoint has an unexpected step count.")
                else:
                    self.agent.save(
                        checkpoint,
                        {
                            **self._checkpoint_extra(),
                            "demonstration_run_id": run_id,
                            "training_seed": cfg.seed,
                            "purpose": "new training-progress demonstration, not original results",
                        },
                    )
                    print(f"[snapshot] {self.step:,} steps: {checkpoint}", flush=True)
            super()._evaluate()

    ProgressTrainer(cfg, force=False).run()


def annotate(frame: Any, stage: str, steps: int, seed: int, episode_step: int,
             episode_return: float, outcome: str) -> Any:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    scene = Image.fromarray(frame).resize((640, 426), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (640, 512), (15, 20, 31))
    canvas.paste(scene, (0, 86))
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default(size=17)
    draw = ImageDraw.Draw(canvas)
    lines = [
        f"{stage.upper()} TRAINING | {steps:,} environment steps | greedy",
        f"Clean scenario | evaluation seed {seed} | episode step {episode_step}",
        f"{'Episode return' if outcome != 'IN PROGRESS' else 'Return so far'}: "
        f"{episode_return:.3f} | Outcome: {outcome}",
    ]
    for index, text in enumerate(lines):
        draw.text((10, 7 + index * 25), text, font=font, fill=(240, 244, 250))
    return np.asarray(canvas)


def record(stage: str, checkpoint: Path, out_dir: Path, cfg: Any, run_id: str,
           evaluation_seed: int) -> dict[str, Any]:
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import torch

    from lander.agents.dqn import DQNAgent
    from lander.envs.factory import make_env

    # Loading only this script's newly generated inference checkpoint is safe and read-only.
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = raw["metadata"]
    steps = STAGES[stage]
    if meta["train_steps"] != steps or meta.get("demonstration_run_id") != run_id:
        raise RuntimeError(f"{checkpoint} is not the expected checkpoint of this run.")
    if meta["seed"] != cfg.seed or raw["agent_config"] != dataclasses.asdict(cfg.agent):
        raise RuntimeError("The checkpoint does not match the original DQN configuration.")
    video = out_dir / f"{stage}.mp4"
    sidecar = out_dir / f"{stage}.json"
    if video.exists() or sidecar.exists():
        if not video.exists() or not sidecar.exists():
            raise FileExistsError(f"Partial recording exists; refusing to overwrite {video}.")
        previous = json.loads(sidecar.read_text(encoding="utf-8"))
        if previous["run_id"] != run_id or previous["video_sha256"] != digest(video):
            raise RuntimeError(f"Existing recording does not match its metadata: {video}")
        if previous["checkpoint_sha256"] != digest(checkpoint):
            raise RuntimeError("The recording's checkpoint has changed.")
        if previous["evaluation_seed"] != evaluation_seed:
            raise RuntimeError("The existing recording uses another evaluation seed.")
        return previous

    agent = DQNAgent.load(checkpoint, device="cpu")
    env = make_env(cfg.env, render_mode="rgb_array")
    writer = imageio.get_writer(
        video,
        fps=FPS,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=16,
        ffmpeg_params=["-crf", "23", "-preset", "medium", "-movflags", "+faststart"],
    )
    frames_written = 0
    cumulative_return = 0.0
    episode_step = 0
    try:
        agent.reset()
        obs, _ = env.reset(seed=evaluation_seed)
        initial_observation = obs.tolist()
        writer.append_data(annotate(
            env.render(), stage, steps, evaluation_seed, 0, 0.0, "IN PROGRESS"
        ))
        frames_written += 1
        while True:
            action = agent.act(obs, explore=False)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_step += 1
            cumulative_return += float(reward)
            done = terminated or truncated
            if episode_step % FRAME_SKIP == 0 or done:
                outcome = "IN PROGRESS"
                if done:
                    episode = info["episode"]
                    outcome = ("LANDED" if episode["landed"] else
                               "CRASHED" if episode["crashed"] else "TIME LIMIT")
                final_frame = annotate(
                    env.render(), stage, steps, evaluation_seed, episode_step,
                    cumulative_return, outcome,
                )
                writer.append_data(final_frame)
                frames_written += 1
            if done:
                break
        if abs(cumulative_return - episode["return"]) > 1e-8:
            raise RuntimeError("Recorded rewards differ from the environment episode metrics.")
        # Preserve the entire trajectory at real-time speed; hold its genuine final frame.
        hold_frames = max(FPS, 10 * FPS - frames_written)
        for _ in range(hold_frames):
            writer.append_data(final_frame)
        frames_written += hold_frames
    finally:
        writer.close()
        env.close()

    if video.stat().st_size >= MAX_BYTES:
        raise RuntimeError(f"{video} exceeds the strict 10 MB limit.")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video)], capture_output=True, text=True
    )
    if "Video: h264" not in probe.stderr:
        raise RuntimeError(f"FFmpeg did not identify {video} as H.264.")
    subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(video), "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    result = {
        "run_id": run_id,
        "stage": stage,
        "training_seed": cfg.seed,
        "evaluation_seed": evaluation_seed,
        "training_steps": steps,
        "checkpoint": display_path(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "checkpoint_metadata": meta,
        "initial_observation": initial_observation,
        "episode_return": episode["return"],
        "episode_outcome": outcome.lower(),
        "episode": episode,
        "video": display_path(video),
        "video_bytes": video.stat().st_size,
        "video_sha256": digest(video),
        "recording": {
            "selection_rule": RULE,
            "greedy": True,
            "scenario": "clean LunarLander-v3; original environment defaults",
            "fps": FPS,
            "simulation_fps": 50,
            "frame_skip": FRAME_SKIP,
            "playback_speed": 1.0,
            "width": 640,
            "height": 512,
            "frames": frames_written,
            "duration_seconds": frames_written / FPS,
            "final_frame_hold_seconds": hold_frames / FPS,
            "codec": "h264 (libx264)",
            "pixel_format": "yuv420p",
            "crf": 23,
            "preset": "medium",
            "faststart": True,
            "entire_episode_included": True,
            "ffmpeg_full_decode_verified": True,
        },
    }
    write_json(sidecar, result)
    print(f"[video] {video.name}: {steps:,} steps, {episode['return']:.3f}, "
          f"{outcome}, {video.stat().st_size:,} bytes", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "results/media/training")
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--evaluation-seed", type=int, default=1_000_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--record-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.training_seed < 0 or args.evaluation_seed < 0:
        parser.error("Seeds must be non-negative.")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    from lander.config import load_config
    from lander.envs.factory import make_env

    info = runtime_info()
    original = load_config(PROJECT_ROOT / "configs/ablation/dqn.yaml")
    if original.train.total_steps != STAGES["final"]:
        raise RuntimeError("The original configuration no longer matches the recording stages.")
    if any(step % original.train.eval_every for step in STAGES.values()):
        raise RuntimeError("Recording stages must coincide with original evaluation steps.")
    if args.check_only:
        env = make_env(original.env, render_mode="rgb_array")
        try:
            env.reset(seed=args.evaluation_seed)
            frame = env.render()
            print(json.dumps({"runtime": info, "render_shape": list(frame.shape)}, indent=2))
        finally:
            env.close()
        return

    out_dir = args.out_dir.resolve()
    cfg = dataclasses.replace(original, seed=args.training_seed, run_root=str(out_dir / "run"))
    manifest = out_dir / "demonstration_run.json"
    current_hashes = source_hashes()
    if args.resume or args.record_only:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["resolved_config"] != cfg.to_dict() or saved["source_sha256"] != current_hashes:
            raise RuntimeError("Configuration or original source differs from the saved run.")
        if saved["evaluation_seed"] != args.evaluation_seed:
            raise RuntimeError("Use the same evaluation seed as this demonstration run.")
        run_id = saved["run_id"]
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
        run_id = str(uuid.uuid4())
        saved = {
            "run_id": run_id,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "New independent demonstration run; not original experimental results.",
            "original_config": "configs/ablation/dqn.yaml (extends configs/base.yaml)",
            "runtime_changes": "Only run_root and explicitly chosen training seed.",
            "training_seed": cfg.seed,
            "evaluation_seed": args.evaluation_seed,
            "selection_rule": RULE,
            "stages": STAGES,
            "resolved_config": cfg.to_dict(),
            "source_sha256": current_hashes,
            "runtime": info,
        }
        write_json(manifest, saved)
    if not args.record_only:
        train(cfg, run_id, allow_resume=args.resume)
    records = []
    for stage, step in STAGES.items():
        checkpoint = cfg.run_dir / "progress_checkpoints" / f"step_{step:06d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Required same-run checkpoint does not exist: {checkpoint}")
        records.append(record(stage, checkpoint, out_dir, cfg, run_id, args.evaluation_seed))
    if any(r["initial_observation"] != records[0]["initial_observation"] for r in records):
        raise RuntimeError("The three recordings do not have identical seeded initial conditions.")
    log = {**saved, "recording_runtime": info, "videos": records}
    log_path = out_dir / "training_media_log.json"
    if log_path.exists():
        raise FileExistsError(f"Refusing to overwrite completed metadata: {log_path}")
    write_json(log_path, log)
    print(f"[complete] {log_path}", flush=True)


if __name__ == "__main__":
    main()
