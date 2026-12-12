"""Export Q-networks to compact JSON for the in-browser forward pass (``docs/js/agent/qnet.js``).

Format::

    {
      "format": 1, "arch": "mlp" | "dueling", "obs_dim": 8, "obs_stack": 1, "n_actions": 4,
      "action_history": false, "hidden_sizes": [256, 256], "variant": "...", "train_steps": ...,
      "layers":    [{"W": [[...], ...], "b": [...]}, ...],   # MLP layers, or the dueling trunk
      "value":     [...],                                     # dueling only
      "advantage": [...]                                      # dueling only
    }

``W`` has PyTorch's ``(out_features, in_features)`` layout; every layer except the last of
each stack is followed by a ReLU. Numbers are rounded to 5 significant digits.

Input format: ``obs_stack`` observations, oldest first; with ``action_history`` they are
followed by one-hot encodings of the last ``obs_stack`` commanded actions (see
``lander.envs.history.ObservationActionHistory``), so ``obs_dim = obs_stack * (8 + 4)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lander.agents.dqn import DQNAgent

SIGNIFICANT_DIGITS = 5


def round_sig(values: np.ndarray, digits: int = SIGNIFICANT_DIGITS) -> list:
    """Round an array to ``digits`` significant digits and return nested Python lists."""
    arr = np.asarray(values, dtype=np.float64)
    flat = [float(f"{v:.{digits}g}") for v in arr.ravel()]
    return np.array(flat).reshape(arr.shape).tolist()


def _linear_layers(module: nn.Module) -> list[dict[str, Any]]:
    return [
        {
            "W": round_sig(m.weight.detach().cpu().numpy()),
            "b": round_sig(m.bias.detach().cpu().numpy()),
        }
        for m in module.modules()
        if isinstance(m, nn.Linear)
    ]


def agent_to_json(agent: DQNAgent) -> dict[str, Any]:
    """Serialize the online network of ``agent``."""
    meta = getattr(agent, "checkpoint_metadata", agent.metadata())
    data: dict[str, Any] = {
        "format": 1,
        "arch": "dueling" if agent.cfg.dueling else "mlp",
        "obs_dim": agent.obs_dim,
        "obs_stack": agent.obs_stack,
        "action_history": bool(agent.action_history),
        "n_actions": agent.n_actions,
        "hidden_sizes": list(agent.cfg.hidden_sizes),
        "variant": agent.variant,
        "double": agent.cfg.double,
        "train_steps": int(meta.get("train_steps", agent.train_steps)),
        "train_fault_type": meta.get("train_fault_type", "none"),
    }
    if agent.cfg.dueling:
        data["layers"] = _linear_layers(agent.q.trunk)
        data["value"] = _linear_layers(agent.q.value)
        data["advantage"] = _linear_layers(agent.q.advantage)
    else:
        data["layers"] = _linear_layers(agent.q.net)
    return data


def export_model(checkpoint: str | Path, out_path: str | Path) -> dict[str, Any]:
    """Load a checkpoint and write its JSON export. Returns the exported dict."""
    agent = DQNAgent.load(checkpoint)
    data = agent_to_json(agent)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return data


def _mlp_forward(layers: list[dict[str, Any]], x: np.ndarray, relu_last: bool) -> np.ndarray:
    for i, layer in enumerate(layers):
        x = x @ np.asarray(layer["W"]).T + np.asarray(layer["b"])
        if i < len(layers) - 1 or relu_last:
            x = np.maximum(x, 0.0)
    return x


def forward_json(model: dict[str, Any], obs: np.ndarray) -> np.ndarray:
    """NumPy forward pass of an exported model (mirrors ``qnet.js``).

    ``obs`` has shape ``(obs_dim,)`` or ``(B, obs_dim)``.
    """
    x = np.asarray(obs, dtype=np.float64)
    if model["arch"] == "mlp":
        return _mlp_forward(model["layers"], x, relu_last=False)
    features = _mlp_forward(model["layers"], x, relu_last=True) if model["layers"] else x
    value = _mlp_forward(model["value"], features, relu_last=False)
    adv = _mlp_forward(model["advantage"], features, relu_last=False)
    return value + adv - adv.mean(axis=-1, keepdims=True)


def max_abs_difference(agent: DQNAgent, model: dict[str, Any], n: int = 64, seed: int = 0) -> float:
    """Largest |Q_torch - Q_json| over random observations (export sanity check)."""
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1.5, 1.5, size=(n, agent.obs_dim)).astype(np.float32)
    with torch.no_grad():
        q_torch = agent.q(torch.as_tensor(obs)).numpy()
    return float(np.abs(q_torch - forward_json(model, obs)).max())
