"""Environment factory: the base env plus wrappers in the right order."""

from __future__ import annotations

import gymnasium as gym

from lander.config import EnvConfig
from lander.envs.faults import apply_faults
from lander.envs.filters import ObservationFilter
from lander.envs.history import ObservationActionHistory, ObservationHistory
from lander.envs.metrics import EpisodeMetrics


def make_env(cfg: EnvConfig, render_mode: str | None = None, seed: int | None = None) -> gym.Env:
    """Create a LunarLander environment from an :class:`EnvConfig`.

    Wrapper order, from the inside out:

    1. ``gym.make`` (includes ``TimeLimit`` -> ``truncated`` after 1000 steps),
    2. ``EpisodeMetrics`` -- sees the true observation and the executed action,
    3. fault injection (``cfg.faults``) -- corrupts actions on the way in and
       observations on the way out,
    4. ``ObservationFilter`` (if ``cfg.filter_alpha`` is set) -- the agent's own sensor
       smoothing, applied to the corrupted observations,
    5. ``ObservationActionHistory`` (if ``cfg.action_history``) or ``ObservationHistory``
       (if ``cfg.obs_stack > 1``) -- stacks what the agent perceives (plus, for the former,
       the actions it commanded).

    Args:
        cfg: Environment configuration.
        render_mode: ``None`` or ``"rgb_array"``.
        seed: Optional seed for the fault RNG (episode seeds passed to ``reset`` win).
    """
    kwargs = {"render_mode": render_mode}
    if cfg.max_episode_steps is not None:
        kwargs["max_episode_steps"] = cfg.max_episode_steps
    env = gym.make(cfg.id, **kwargs)
    env = EpisodeMetrics(env)
    env = apply_faults(env, cfg.faults, seed=seed)
    if cfg.filter_alpha is not None:
        env = ObservationFilter(env, cfg.filter_alpha)
    if cfg.action_history:
        env = ObservationActionHistory(env, cfg.obs_stack)
    elif cfg.obs_stack > 1:
        env = ObservationHistory(env, cfg.obs_stack)
    return env
