"""Seeding helpers for reproducible experiments."""

from __future__ import annotations

import os
import random
import zlib
from typing import Any

import numpy as np
import torch


def set_global_seed(seed: int, deterministic_torch: bool = False) -> None:
    """Seed Python's ``random``, NumPy's global RNG and PyTorch (CPU and CUDA).

    Args:
        seed: Non-negative integer seed.
        deterministic_torch: Also ask PyTorch for deterministic kernels (slower on GPU).
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects subprocesses only
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def derive_seed(seed: int, stream: str) -> int:
    """Derive an independent, stable 31-bit seed for a named stream (e.g. ``"eval_env"``).

    Uses CRC32 rather than ``hash()`` so the result does not depend on ``PYTHONHASHSEED``.
    """
    return (zlib.crc32(f"{seed}:{stream}".encode()) ^ (seed * 2654435761)) % 2**31


def episode_seeds(base_seed: int, n: int) -> list[int]:
    """Return the fixed list of ``n`` episode seeds starting at ``base_seed``."""
    return [base_seed + i for i in range(n)]


def seed_env(env: Any, seed: int) -> tuple[Any, dict]:
    """Reset ``env`` with ``seed`` and seed its action and observation spaces.

    Returns:
        The ``(observation, info)`` pair from the seeded reset.
    """
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env.reset(seed=seed)
