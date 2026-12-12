"""Record episodes as GIF (or MP4) files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

from lander.agents.baselines import Agent


def record_episode(
    env: gym.Env,
    agent: Agent,
    seed: int,
    frame_skip: int = 2,
    caption: str | None = None,
    width: int = 480,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run one greedy episode on an ``rgb_array`` env and collect frames.

    Args:
        env: Environment created with ``render_mode="rgb_array"``.
        agent: Agent to run.
        seed: Episode seed.
        frame_skip: Keep every ``frame_skip``-th frame (2 -> 25 fps playback of a 50 Hz sim).
        caption: Optional text drawn in the top-left corner (fault status is appended).
        width: Output width in pixels (height keeps the aspect ratio).

    Returns:
        ``(frames, episode_record)``.
    """
    agent.reset()
    obs, info = env.reset(seed=seed)
    frames = [_annotate(env.render(), caption, info, width)]
    step = 0
    while True:
        obs, _, terminated, truncated, info = env.step(agent.act(obs))
        step += 1
        done = terminated or truncated
        if step % frame_skip == 0 or done:
            frames.append(_annotate(env.render(), caption, info, width))
        if done:
            break
    ep = info["episode"]
    outcome = "LANDED" if ep["landed"] else "CRASHED" if ep["crashed"] else "TIME LIMIT"
    final = _annotate(env.render(), caption, info, width, f"{outcome}  return {ep['return']:.0f}")
    frames.extend([final] * 25)  # hold the last frame for ~1 s
    return frames, {"seed": seed, **ep}


def _annotate(
    frame: np.ndarray, caption: str | None, info: dict, width: int, banner: str | None = None
) -> np.ndarray:
    img = Image.fromarray(frame)
    if width and img.width != width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    lines = [caption] if caption else []
    if info.get("fault_type", "none") != "none":
        status = "ACTIVE" if info.get("fault_active") else f"at step {info.get('fault_onset')}"
        side = f" ({info['fault_side']})" if "fault_side" in info else ""
        lines.append(f"fault: {info['fault_type']}{side} sev {info['fault_severity']:.2f} {status}")
    for i, text in enumerate(lines):
        draw.text((8, 6 + 14 * i), text, fill=(235, 235, 235))
    if banner:
        draw.text((8, img.height - 20), banner, fill=(200, 30, 30))
    return np.asarray(img)


def save_animation(frames: list[np.ndarray], path: str | Path, fps: int = 25) -> Path:
    """Save frames as a looping GIF (or MP4 if ``path`` ends with ``.mp4``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".mp4":
        iio.imwrite(path, np.stack(frames), fps=fps, codec="libx264")
    else:
        iio.imwrite(path, np.stack(frames), duration=1000 / fps, loop=0)
    return path
