"""Strict JSON output: NaN and infinity become ``null``.

Python's ``json`` module writes ``NaN``/``Infinity`` by default, which is not valid JSON and
breaks browsers and other strict parsers. Aggregated statistics often contain NaN (for
example "steps to 200" when no seed reached 200), so every summary file goes through here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def json_safe(obj: Any) -> Any:
    """Return a copy of ``obj`` with NaN/inf replaced by ``None`` and NumPy scalars unwrapped."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path: str | Path, obj: Any, indent: int | None = 2) -> Path:
    """Write ``obj`` as strict JSON (UTF-8), creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(obj), indent=indent, allow_nan=False), encoding="utf-8")
    return path
