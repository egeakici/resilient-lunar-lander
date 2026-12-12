"""Fault injection wrappers: engine failures and faulty sensors.

Every fault is split into two parts:

* a :class:`FaultModel` with the pure fault logic (how an action or observation is
  corrupted for a given severity), and
* the :class:`FaultInjection` wrapper, which handles the shared behaviour: sampling the
  onset step, seeding, and the ``fault_type`` / ``fault_active`` / ``fault_severity`` info
  keys.

Faults never change the reward and never reveal themselves in the observation.

Action naming follows Gymnasium (verified in ``tests/test_envs.py``): action 1 fires the
*left* orientation engine and pushes the lander towards -x (it also rotates it
counter-clockwise); action 3 fires the *right* orientation engine (+x, clockwise).

Sensor noise scale: LunarLander observations are normalised so that the useful range of the
six continuous dimensions is roughly [-1, 1] (position in half-viewport units, velocities
scaled to similar magnitudes). ``max_sigma = 0.5`` therefore means that at severity 1 the
noise standard deviation is about a quarter of the useful range of each dimension: large
enough to break a policy that trusts single observations, small enough that averaging over
time still recovers the signal.
"""

from __future__ import annotations

import zlib
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np

from lander.config import FAULT_TYPES, FaultConfig

NOOP, LEFT_ENGINE, MAIN_ENGINE, RIGHT_ENGINE = 0, 1, 2, 3
CONTINUOUS_DIMS = 6  # obs[0:6] are continuous; obs[6:8] are the leg-contact flags


def _check_severity(severity: float) -> float:
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    return float(severity)


# --------------------------------------------------------------------------------------
# Fault models (pure logic)
# --------------------------------------------------------------------------------------


class FaultModel:
    """Base class: no-op fault. Subclasses override the hooks they need."""

    name = "none"

    def __init__(self, severity: float = 0.0) -> None:
        self.severity = _check_severity(severity)

    def on_reset(self, rng: np.random.Generator) -> None:
        """Called at every reset, before the first observation is processed."""

    def apply_action(self, action: int, rng: np.random.Generator, active: bool) -> int:
        """Return the action that is actually executed."""
        return action

    def apply_observation(
        self, obs: np.ndarray, rng: np.random.Generator, active: bool
    ) -> np.ndarray:
        """Return the observation the agent receives. Called for every observation."""
        return obs

    def describe(self) -> dict[str, Any]:
        """Extra info for logging (e.g. which side failed)."""
        return {}


class SideEngineFailureModel(FaultModel):
    """A side engine fails to fire with probability ``severity`` per step (1.0 = dead)."""

    name = "side_engine"

    def __init__(self, severity: float = 1.0, side: str = "random") -> None:
        super().__init__(severity)
        if side not in ("left", "right", "random"):
            raise ValueError(f"side must be left, right or random, got {side!r}")
        self.side_setting = side
        self.side = "left" if side == "random" else side

    @property
    def blocked_action(self) -> int:
        return LEFT_ENGINE if self.side == "left" else RIGHT_ENGINE

    def on_reset(self, rng: np.random.Generator) -> None:
        if self.side_setting == "random":
            self.side = "left" if rng.random() < 0.5 else "right"

    def apply_action(self, action: int, rng: np.random.Generator, active: bool) -> int:
        if active and action == self.blocked_action and rng.random() < self.severity:
            return NOOP
        return action

    def describe(self) -> dict[str, Any]:
        return {"fault_side": self.side}


class MainEngineSputterModel(FaultModel):
    """The main engine misfires (no-op) with probability ``p = severity * max_sputter``.

    ``max_sputter < 1`` so the main engine never dies completely: without it, a lander
    cannot land at all.
    """

    name = "main_sputter"

    def __init__(self, severity: float = 1.0, max_sputter: float = 0.8) -> None:
        super().__init__(severity)
        if not 0.0 <= max_sputter < 1.0:
            raise ValueError(f"max_sputter must be in [0, 1), got {max_sputter}")
        self.p = self.severity * max_sputter

    def apply_action(self, action: int, rng: np.random.Generator, active: bool) -> int:
        if active and action == MAIN_ENGINE and rng.random() < self.p:
            return NOOP
        return action


class SensorNoiseModel(FaultModel):
    """Gaussian noise ``N(0, sigma^2)`` on the 6 continuous dims, ``sigma = sev * max_sigma``."""

    name = "sensor_noise"

    def __init__(self, severity: float = 1.0, max_sigma: float = 0.5) -> None:
        super().__init__(severity)
        self.sigma = self.severity * max_sigma

    def apply_observation(
        self, obs: np.ndarray, rng: np.random.Generator, active: bool
    ) -> np.ndarray:
        if not active or self.sigma == 0.0:
            return obs
        noisy = np.array(obs, dtype=np.float32, copy=True)
        noisy[:CONTINUOUS_DIMS] += rng.normal(0.0, self.sigma, CONTINUOUS_DIMS).astype(np.float32)
        return noisy


class SensorDelayModel(FaultModel):
    """The agent receives the observation from ``k = round(sev * max_delay)`` steps ago.

    A FIFO buffer of true observations is kept from the first step on (padded with the first
    observation), so when the fault activates mid-flight it immediately serves stale data.
    """

    name = "sensor_delay"

    def __init__(self, severity: float = 1.0, max_delay: int = 10) -> None:
        super().__init__(severity)
        self.k = int(round(self.severity * max_delay))
        self._buffer: deque[np.ndarray] = deque(maxlen=self.k + 1)

    def on_reset(self, rng: np.random.Generator) -> None:
        self._buffer.clear()

    def apply_observation(
        self, obs: np.ndarray, rng: np.random.Generator, active: bool
    ) -> np.ndarray:
        obs = np.array(obs, dtype=np.float32, copy=True)
        if not self._buffer:
            self._buffer.extend(obs.copy() for _ in range(self.k + 1))
        else:
            self._buffer.append(obs)
        return self._buffer[0].copy() if active else obs


def make_fault_model(fault_type: str, severity: float, cfg: FaultConfig) -> FaultModel:
    """Build the fault model for ``fault_type`` with the parameters from ``cfg``."""
    if fault_type == "none":
        return FaultModel(0.0)
    if fault_type == "side_engine":
        return SideEngineFailureModel(severity, cfg.side)
    if fault_type == "main_sputter":
        return MainEngineSputterModel(severity, cfg.max_sputter)
    if fault_type == "sensor_noise":
        return SensorNoiseModel(severity, cfg.max_sigma)
    if fault_type == "sensor_delay":
        return SensorDelayModel(severity, cfg.max_delay)
    raise ValueError(f"Unknown fault type {fault_type!r}; expected none or one of {FAULT_TYPES}")


# --------------------------------------------------------------------------------------
# Wrappers
# --------------------------------------------------------------------------------------


class FaultInjection(gym.Wrapper):
    """Apply a :class:`FaultModel` from a random onset step on.

    The onset is sampled uniformly from ``[onset_min, onset_max]`` at each reset; the fault
    is active from that step on (``onset = 0``: broken from the start). The wrapper's RNG is
    re-seeded from the reset seed, so an episode seed fully determines the scenario.

    Args:
        env: Environment to wrap (should already be wrapped in ``EpisodeMetrics``).
        model: The fault logic.
        onset_min: Earliest onset step.
        onset_max: Latest onset step.
        seed: Seed for the fault RNG when ``reset`` is called without a seed.
    """

    def __init__(
        self,
        env: gym.Env,
        model: FaultModel,
        onset_min: int = 0,
        onset_max: int = 150,
        seed: int | None = None,
    ) -> None:
        super().__init__(env)
        if not 0 <= onset_min <= onset_max:
            raise ValueError(f"need 0 <= onset_min <= onset_max, got {onset_min}, {onset_max}")
        self.model = model
        self.onset_min = onset_min
        self.onset_max = onset_max
        self._salt = zlib.crc32(type(self).__name__.encode())
        self.rng = np.random.default_rng(None if seed is None else [seed, self._salt])
        self.t = 0
        self.onset = 0

    @property
    def fault_active(self) -> bool:
        """Whether the fault is active at the current step."""
        return self.model.severity > 0.0 and self.t >= self.onset

    def _select_model(self) -> None:
        """Hook for subclasses that choose a new fault model at every reset."""

    def _fault_info(self) -> dict[str, Any]:
        info = {
            "fault_type": self.model.name,
            "fault_active": self.fault_active,
            "fault_severity": self.model.severity,
            "fault_onset": self.onset,
        }
        info.update(self.model.describe())
        return info

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng([seed, self._salt])
        self._select_model()
        self.onset = int(self.rng.integers(self.onset_min, self.onset_max + 1))
        self.t = 0
        self.model.on_reset(self.rng)
        obs, info = self.env.reset(seed=seed, options=options)
        obs = self.model.apply_observation(obs, self.rng, self.fault_active)
        return obs, {**info, **self._fault_info()}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        executed = self.model.apply_action(int(action), self.rng, self.fault_active)
        obs, reward, terminated, truncated, info = self.env.step(executed)
        self.t += 1
        obs = self.model.apply_observation(obs, self.rng, self.fault_active)
        return obs, reward, terminated, truncated, {**info, **self._fault_info()}


class SideEngineFailure(FaultInjection):
    """Side engine failure. ``side``: ``left`` (action 1), ``right`` (action 3) or ``random``."""

    def __init__(
        self, env: gym.Env, severity: float = 1.0, side: str = "random", **kwargs: Any
    ) -> None:
        super().__init__(env, SideEngineFailureModel(severity, side), **kwargs)


class MainEngineSputter(FaultInjection):
    """Sputtering main engine: action 2 misfires with probability ``severity * max_sputter``."""

    def __init__(
        self, env: gym.Env, severity: float = 1.0, max_sputter: float = 0.8, **kwargs: Any
    ) -> None:
        super().__init__(env, MainEngineSputterModel(severity, max_sputter), **kwargs)


class SensorNoise(FaultInjection):
    """Gaussian sensor noise on the continuous observation dimensions."""

    def __init__(
        self, env: gym.Env, severity: float = 1.0, max_sigma: float = 0.5, **kwargs: Any
    ) -> None:
        super().__init__(env, SensorNoiseModel(severity, max_sigma), **kwargs)


class SensorDelay(FaultInjection):
    """Delayed observations (the agent sees the state from ``k`` steps ago)."""

    def __init__(
        self, env: gym.Env, severity: float = 1.0, max_delay: int = 10, **kwargs: Any
    ) -> None:
        super().__init__(env, SensorDelayModel(severity, max_delay), **kwargs)


class RandomFaults(FaultInjection):
    """Training-time fault randomisation, with optional severity caps and curriculum.

    At every reset: with probability ``cfg.p_none`` the episode is fault-free; otherwise a
    fault type is drawn uniformly from ``cfg.random_types`` and a severity uniformly from
    ``[lower, upper(type)]`` (see :meth:`severity_range`). The onset is sampled as for every
    fault.

    * ``cfg.severity_caps`` limits the upper severity per fault type (e.g. to keep
      physically unrecoverable sputter levels out of training).
    * ``cfg.curriculum_start``: the upper severity of every type rises linearly from this value
      to its cap over the first ``cfg.curriculum_fraction`` of training. The trainer reports
      training progress with :meth:`set_progress`; without it, progress is 1 (full range).
    """

    def __init__(self, env: gym.Env, cfg: FaultConfig, seed: int | None = None) -> None:
        unknown = set(cfg.random_types) - set(FAULT_TYPES)
        if unknown or not cfg.random_types:
            raise ValueError(f"random_types must be a non-empty subset of {FAULT_TYPES}")
        if not 0.0 <= cfg.severity_min <= cfg.severity_max <= 1.0:
            raise ValueError("need 0 <= severity_min <= severity_max <= 1")
        if not 0.0 <= cfg.p_none <= 1.0:
            raise ValueError("p_none must be in [0, 1]")
        bad_caps = {k: v for k, v in cfg.severity_caps.items() if k not in FAULT_TYPES}
        if bad_caps or not all(0.0 <= float(v) <= 1.0 for v in cfg.severity_caps.values()):
            raise ValueError(
                f"severity_caps must map fault types to [0, 1], got {cfg.severity_caps}"
            )
        if cfg.curriculum_start is not None and not 0.0 <= cfg.curriculum_start <= 1.0:
            raise ValueError("curriculum_start must be in [0, 1]")
        if not 0.0 < cfg.curriculum_fraction <= 1.0:
            raise ValueError("curriculum_fraction must be in (0, 1]")
        super().__init__(env, FaultModel(0.0), cfg.onset_min, cfg.onset_max, seed)
        self.cfg = cfg
        self.progress = 1.0

    def set_progress(self, progress: float) -> None:
        """Training progress in [0, 1] (drives the curriculum; takes effect at the next reset)."""
        self.progress = float(np.clip(progress, 0.0, 1.0))

    def severity_cap(self, fault_type: str) -> float:
        """Upper severity limit of ``fault_type`` once the curriculum is complete."""
        return min(float(self.cfg.severity_caps.get(fault_type, 1.0)), self.cfg.severity_max)

    def severity_range(self, fault_type: str) -> tuple[float, float]:
        """``(lower, upper)`` severity of ``fault_type`` at the current progress."""
        cap = self.severity_cap(fault_type)
        upper = cap
        start = self.cfg.curriculum_start
        if start is not None and start < cap:
            level = min(1.0, self.progress / self.cfg.curriculum_fraction)
            upper = start + (cap - start) * level
        return min(self.cfg.severity_min, upper), upper

    def _select_model(self) -> None:
        if self.rng.random() < self.cfg.p_none:
            self.model = FaultModel(0.0)
            return
        fault_type = self.cfg.random_types[int(self.rng.integers(len(self.cfg.random_types)))]
        lower, upper = self.severity_range(fault_type)
        severity = float(self.rng.uniform(lower, upper))
        self.model = make_fault_model(fault_type, severity, self.cfg)


def find_wrapper(env: gym.Env, cls: type) -> Any:
    """The first wrapper of type ``cls`` in ``env``'s wrapper chain (or ``None``)."""
    current: Any = env
    while current is not None:
        if isinstance(current, cls):
            return current
        current = getattr(current, "env", None)
    return None


def apply_faults(env: gym.Env, cfg: FaultConfig, seed: int | None = None) -> gym.Env:
    """Wrap ``env`` according to a :class:`FaultConfig` (``type: none`` returns ``env``)."""
    onset = {"onset_min": cfg.onset_min, "onset_max": cfg.onset_max, "seed": seed}
    if cfg.type == "none":
        return env
    if cfg.type == "random":
        return RandomFaults(env, cfg, seed)
    if cfg.type == "side_engine":
        return SideEngineFailure(env, cfg.severity, cfg.side, **onset)
    if cfg.type == "main_sputter":
        return MainEngineSputter(env, cfg.severity, cfg.max_sputter, **onset)
    if cfg.type == "sensor_noise":
        return SensorNoise(env, cfg.severity, cfg.max_sigma, **onset)
    if cfg.type == "sensor_delay":
        return SensorDelay(env, cfg.severity, cfg.max_delay, **onset)
    raise ValueError(f"Unknown fault type {cfg.type!r}")
