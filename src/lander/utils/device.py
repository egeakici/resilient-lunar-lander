"""Torch device selection."""

from __future__ import annotations

import torch

VALID_DEVICES = ("auto", "cpu", "cuda", "mps")


def resolve_device(name: str = "cpu") -> torch.device:
    """Map a config value (``auto|cpu|cuda|mps``) to a ``torch.device``.

    The project default is ``cpu``: the small MLPs used here usually train faster on the
    CPU than with the per-step transfer overhead of a GPU. ``auto`` picks the best
    available accelerator (CUDA, then MPS, then CPU).
    """
    name = name.lower()
    if name not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {name!r}")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' requested but MPS is not available")
    return torch.device(name)
