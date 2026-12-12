"""Tests of the v2 building blocks: memory input, sensor filter, capped curriculum faults,
fine-tuning initialisation, robust validation and selection, analysis and showcase helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from lander.agents.dqn import DQNAgent, parameter_groups
from lander.agents.registry import agent_label, env_config_for, load_agent, parse_spec
from lander.config import AgentConfig, EnvConfig, FaultConfig, ValidationConfig, load_config
from lander.envs.factory import make_env
from lander.envs.faults import RandomFaults, find_wrapper
from lander.envs.filters import DEFAULT_FILTER_ALPHA, EMAFilter, ObservationFilter
from lander.envs.history import ObservationActionHistory
from lander.envs.metrics import EpisodeMetrics
from lander.evaluation.analysis import holm, mcnemar_exact, recoverability, severity_caps
from lander.evaluation.fault_suite import agent_fingerprint
from lander.evaluation.showcase import representative_index
from lander.export.weights import agent_to_json, forward_json, max_abs_difference
from lander.training.finetune import init_from_checkpoint, newest_obs_columns
from lander.training.trainer import Trainer
from lander.training.validation import is_better, parse_cells, run_validation, selection_key
from lander.utils import plotting

ROOT = Path(__file__).resolve().parents[1]
SMALL = AgentConfig(hidden_sizes=[16, 16])


def small_agent(obs_stack: int = 1, action_history: bool = False, **cfg) -> DQNAgent:
    obs_dim = obs_stack * 8 + (obs_stack * 4 if action_history else 0)
    agent_cfg = AgentConfig(hidden_sizes=[16, 16], **cfg)
    return DQNAgent(
        obs_dim, 4, agent_cfg, seed=0, obs_stack=obs_stack, action_history=action_history
    )


# --------------------------------------------------------------------- memory input


def test_action_history_layout_and_reset() -> None:
    env = make_env(EnvConfig(obs_stack=3, action_history=True))
    assert isinstance(env, ObservationActionHistory)
    assert env.observation_space.shape == (3 * 12,)
    obs, _ = env.reset(seed=1)
    first = obs[:8]
    assert np.allclose(obs[:24], np.tile(first, 3))  # padded with the first observation
    assert np.all(obs[24:] == 0.0)  # "no action yet"
    obs2, *_ = env.step(2)
    obs3, *_ = env.step(1)
    assert np.allclose(obs3[8:16], obs2[16:24])  # observation block shifts left
    actions = obs3[24:].reshape(3, 4)
    assert actions[0].tolist() == [0, 0, 0, 0]
    assert actions[1].tolist() == [0, 0, 1, 0]  # a_(t-2) = 2
    assert actions[2].tolist() == [0, 1, 0, 0]  # a_(t-1) = 1 (newest last)
    obs4, _ = env.reset(seed=2)
    assert np.all(obs4[24:] == 0.0)


def test_action_history_records_commanded_not_executed_action() -> None:
    faults = FaultConfig(type="side_engine", severity=1.0, side="left", onset_min=0, onset_max=0)
    env = make_env(EnvConfig(obs_stack=2, action_history=True, faults=faults))
    env.reset(seed=0)
    obs, *_ = env.step(1)  # left engine is dead: executed action is 0
    assert obs[16:].reshape(2, 4)[1].tolist() == [0, 1, 0, 0]
    assert find_wrapper(env, EpisodeMetrics) is not None


# --------------------------------------------------------------------- sensor filter


def test_ema_filter_math_and_flags_pass_through() -> None:
    f = EMAFilter(alpha=0.5)
    x0 = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float32)
    x1 = np.array([3, 3, 3, 3, 3, 3, 0, 1], dtype=np.float32)
    assert np.allclose(f(x0), x0)  # y_0 = x_0
    y1 = f(x1)
    assert np.allclose(y1[:6], 2.0) and y1[6:].tolist() == [0.0, 1.0]
    f.reset()
    assert np.allclose(f(x1), x1)
    assert np.allclose(EMAFilter(alpha=1.0)(x1), x1)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            EMAFilter(alpha=bad)


def test_filter_wrapper_order_and_reset() -> None:
    cfg = EnvConfig(
        obs_stack=2,
        filter_alpha=0.3,
        faults=FaultConfig(type="sensor_noise", severity=1.0, onset_min=0, onset_max=0),
    )
    env = make_env(cfg)
    filt = find_wrapper(env, ObservationFilter)
    assert filt is not None and filt.alpha == pytest.approx(0.3)
    # history outside the filter, faults inside it
    assert find_wrapper(filt, ObservationActionHistory) is None
    assert type(filt.env).__name__ == "SensorNoise"
    env.reset(seed=3)
    for _ in range(5):
        env.step(0)
    env.reset(seed=4)
    assert filt.filter.state is not None  # re-initialised from the first observation


def test_filter_smooths_sensor_noise() -> None:
    noise = FaultConfig(type="sensor_noise", severity=1.0, onset_min=0, onset_max=0)

    def jitter(alpha: float | None) -> float:
        env = make_env(EnvConfig(faults=noise, filter_alpha=alpha))
        obs, _ = env.reset(seed=5)
        seen = [obs]
        for _ in range(60):
            seen.append(env.step(0)[0])
        return float(np.abs(np.diff(np.array(seen)[:, :6], axis=0)).mean())

    assert jitter(0.3) < 0.6 * jitter(None)


# --------------------------------------------------------------------- capped curriculum


def _random_faults(**kw) -> RandomFaults:
    cfg = FaultConfig(type="random", p_none=0.0, severity_min=0.1, **kw)
    env = make_env(EnvConfig(faults=cfg))
    wrapper = find_wrapper(env, RandomFaults)
    assert wrapper is not None
    return wrapper


def test_random_faults_caps_and_curriculum() -> None:
    caps = {"main_sputter": 0.5, "sensor_noise": 0.5}
    rf = _random_faults(severity_caps=caps, curriculum_start=0.2, curriculum_fraction=0.5)
    assert rf.severity_cap("main_sputter") == 0.5 and rf.severity_cap("side_engine") == 1.0
    rf.set_progress(0.0)
    assert rf.severity_range("side_engine") == (0.1, pytest.approx(0.2))
    rf.set_progress(0.25)  # halfway through the curriculum
    assert rf.severity_range("side_engine")[1] == pytest.approx(0.6)
    assert rf.severity_range("main_sputter")[1] == pytest.approx(0.35)
    rf.set_progress(0.9)
    assert rf.severity_range("main_sputter") == (0.1, pytest.approx(0.5))
    rf.set_progress(7.0)
    assert rf.progress == 1.0


def test_random_faults_never_exceed_cap() -> None:
    rf = _random_faults(severity_caps={t: 0.3 for t in FaultConfig().random_types})
    for seed in range(60):
        rf.reset(seed=seed)
        assert rf.model.severity <= 0.3 + 1e-9


def test_random_faults_bad_caps() -> None:
    with pytest.raises(ValueError):
        _random_faults(severity_caps={"warp_drive": 0.5})
    with pytest.raises(ValueError):
        _random_faults(severity_caps={"main_sputter": 1.5})


# --------------------------------------------------------------------- registry


def test_parse_spec_and_labels(tmp_path: Path) -> None:
    assert parse_spec("heuristic") == ("heuristic", None)
    assert parse_spec("models/baseline.pt+filter") == ("models/baseline.pt", DEFAULT_FILTER_ALPHA)
    assert parse_spec("models/x.pt+filter=0.3") == ("models/x.pt", 0.3)
    with pytest.raises(ValueError):
        parse_spec("models/x.pt+filterish")
    with pytest.raises(ValueError):
        parse_spec("models/x.pt+filter=2")
    assert agent_label("models/fault_aware_v2.pt+filter") == "fault_aware_v2+filter"
    assert agent_label("heuristic") == "heuristic"

    path = tmp_path / "mem.pt"
    small_agent(obs_stack=3, action_history=True).save(path)
    agent = load_agent(f"{path.as_posix()}+filter=0.4")
    assert agent.name == "mem+filter" and agent.filter_alpha == 0.4
    env_cfg = env_config_for(agent, FaultConfig(type="sensor_noise", severity=0.5))
    assert (env_cfg.obs_stack, env_cfg.action_history, env_cfg.filter_alpha) == (3, True, 0.4)
    assert env_cfg.faults.type == "sensor_noise"
    assert env_config_for(load_agent("heuristic")).filter_alpha is None


def test_fingerprint_separates_filtered_agents(tmp_path: Path) -> None:
    path = tmp_path / "a.pt"
    small_agent().save(path)
    plain = agent_fingerprint(path.as_posix())
    assert agent_fingerprint(f"{path.as_posix()}+filter") == f"{plain}-f{DEFAULT_FILTER_ALPHA:g}"
    assert agent_fingerprint("heuristic+filter=0.5") == "heuristic-f0.5"


# --------------------------------------------------------------------- fine-tuning


def test_widened_network_reproduces_source_q_values(tmp_path: Path) -> None:
    src = small_agent(dueling=True)
    path = tmp_path / "src.pt"
    src.save(path)
    dst = small_agent(obs_stack=8, action_history=True, dueling=True)
    info = init_from_checkpoint(dst, path)
    assert info["init_widened_input"] is True
    env = make_env(EnvConfig(obs_stack=8, action_history=True))
    obs, _ = env.reset(seed=0)
    for t in range(20):
        newest = obs[newest_obs_columns(dst)]
        assert np.allclose(dst.q_values(obs), src.q_values(newest), atol=1e-5)
        obs, *_ = env.step(t % 4)
    for p, q in zip(dst.q.parameters(), dst.target.parameters(), strict=True):
        assert torch.equal(p, q)  # the target network starts as a copy


def test_init_from_checkpoint_rejects_architecture_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "src.pt"
    small_agent(dueling=False).save(path)
    with pytest.raises(ValueError, match="dueling"):
        init_from_checkpoint(small_agent(dueling=True), path)
    other = DQNAgent(8, 4, AgentConfig(hidden_sizes=[32, 32]), seed=0)
    with pytest.raises(ValueError, match="hidden"):
        init_from_checkpoint(other, path)


def test_parameter_groups_scale_only_the_input_layer() -> None:
    agent = small_agent(obs_stack=8, action_history=True)
    assert len(parameter_groups(agent.q, agent.obs_dim, 1e-4, 1.0)) == len(
        list(agent.q.parameters())
    )
    groups = parameter_groups(agent.q, agent.obs_dim, 1e-4, 0.125)
    assert [g["lr"] for g in groups] == [pytest.approx(1e-4), pytest.approx(1.25e-5)]
    assert len(groups[1]["params"]) == 1 and groups[1]["params"][0].shape[1] == 96
    scaled = small_agent(obs_stack=8, action_history=True, input_lr_scale=0.125)
    assert len(scaled.optimizer.param_groups) == 2


# --------------------------------------------------------------------- validation


def test_parse_cells() -> None:
    assert parse_cells(["side_engine:1.0", "sensor_noise:0.25"]) == [
        ("side_engine", 1.0),
        ("sensor_noise", 0.25),
    ]
    for bad in (["side_engine"], ["warp:0.5"], ["sensor_delay:0"], ["sensor_delay:1.5"]):
        with pytest.raises(ValueError):
            parse_cells(bad)


def test_selection_rule_prefers_eligible_robust_checkpoints() -> None:
    def r(score: float, clean: float, eligible: bool) -> dict:
        return {"robust_score": score, "clean_success": clean, "eligible": eligible}

    baseline = r(0.47, 0.95, True)
    robust_but_bad_clean = r(0.90, 0.80, False)
    better = r(0.55, 0.96, True)
    assert not is_better(robust_but_bad_clean, baseline)
    assert is_better(better, baseline)
    assert not is_better(r(0.55, 0.96, True), better)  # ties keep the earlier checkpoint
    assert is_better(r(0.1, 0.9, False), r(0.9, 0.8, False))  # none eligible: clean wins
    assert selection_key(baseline) > selection_key(robust_but_bad_clean)


def test_run_validation_smoke() -> None:
    vcfg = ValidationConfig(
        clean_episodes=2, episodes_per_cell=2, cells=["side_engine:1.0", "sensor_noise:0.5"]
    )
    result = run_validation(load_agent("heuristic"), EnvConfig(), vcfg)
    assert set(result["cells"]) == {"side_engine:1", "sensor_noise:0.5"}
    landed = [c["landed"] for c in result["cells"].values()]
    assert result["robust_score"] == pytest.approx(sum(landed) / 2)
    assert result["eligible"] == (result["clean_success"] >= vcfg.min_clean_success)


def test_trainer_robust_finetune_smoke(tmp_path: Path) -> None:
    src = tmp_path / "src.pt"
    small_agent(obs_stack=1).save(src)
    cfg = load_config(
        ROOT / "configs/faults/fault_aware_v2_memory.yaml",
        [
            f"run_root={(tmp_path / 'runs').as_posix()}",
            f"train.init_from={src.as_posix()}",
            "agent.double=false",
            "agent.dueling=false",
            "agent.hidden_sizes=[16, 16]",
            "agent.learning_starts=50",
            "agent.buffer_size=500",
            "agent.batch_size=16",
            "env.obs_stack=2",
            "env.max_episode_steps=60",
            "train.total_steps=200",
            "train.eval_every=100",
            "train.final_eval_episodes=2",
            "train.progress_bar=false",
            "train.validation.clean_episodes=2",
            "train.validation.episodes_per_cell=1",
            "train.validation.cells=[side_engine:1.0]",
        ],
    )
    result = Trainer(cfg).run()
    evals = pd.read_csv(cfg.run_dir / "eval.csv")
    assert evals["step"].tolist() == [0, 100, 200]  # step 0 = the source network
    assert {"robust_score", "eligible", "landed[side_engine:1]"} <= set(evals.columns)
    final = json.loads((cfg.run_dir / "final_eval.json").read_text(encoding="utf-8"))
    assert final["selection"] == "robust" and final["best_step"] in (0, 100, 200)
    assert {"final_robust_score", "final_clean_success", "final_eligible"} <= set(final)
    assert result["init_from"] == src.as_posix()
    best = DQNAgent.load(cfg.run_dir / "best.pt")
    assert best.action_history and best.obs_stack == 2 and best.obs_dim == 24


# --------------------------------------------------------------------- export


def test_memory_model_export_matches_torch() -> None:
    agent = small_agent(obs_stack=8, action_history=True, dueling=True)
    model = agent_to_json(agent)
    assert model["action_history"] is True and model["obs_dim"] == 96
    assert max_abs_difference(agent, model) < 1e-4
    obs = np.zeros(96, dtype=np.float32)
    assert forward_json(model, obs).shape == (4,)


# --------------------------------------------------------------------- analysis


def test_mcnemar_and_holm() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)
    assert mcnemar_exact(3, 3) == 1.0
    adjusted = holm([0.01, 0.04, 0.03])
    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_recoverability_and_caps() -> None:
    rows = []
    for sev, rates in [(0.25, (0.9, 0.5)), (0.5, (0.4, 0.2)), (0.75, (0.1, 0.0)), (1.0, (0.5, 0))]:
        for agent, rate in zip(("baseline", "heuristic"), rates, strict=True):
            rows.append(
                {"agent": agent, "fault": "main_sputter", "severity": sev, "landed_rate": rate}
            )
    rows.append({"agent": "random", "fault": "main_sputter", "severity": 0.75, "landed_rate": 1.0})
    recov = recoverability(pd.DataFrame(rows))
    assert recov["class"].tolist() == ["recoverable", "partial", "unrecoverable", "partial"]
    # the cap stops at the first unrecoverable severity, even if a later one is partial
    assert severity_caps(recov) == {"main_sputter": 0.5}


# --------------------------------------------------------------------- showcase / plotting


def test_representative_index() -> None:
    outcomes = [
        {"landed": True, "return": 250},
        {"landed": False, "return": -100},
        {"landed": True, "return": 230},
        {"landed": True, "return": 280},
    ]
    assert representative_index(outcomes) == 0  # majority landed, median return 250
    crashed = [{"landed": False, "return": r} for r in (-50, -10, -200)] + [
        {"landed": True, "return": 240}
    ]
    assert representative_index(crashed) == 0
    # even count: the lower median, never a rounding-dependent near-tie
    even = [{"landed": True, "return": r} for r in (274.85, 285.6, 274.2, 287.6)]
    assert representative_index(even) == 0
    even[0]["return"] = 274.8  # tiny change: same pick
    assert representative_index(even) == 0
    with pytest.raises(ValueError):
        representative_index([])


def test_plotting_names_for_filtered_and_v2_agents() -> None:
    assert plotting.base_name("baseline+filter") == "baseline"
    assert plotting.is_filtered("baseline+filter") and not plotting.is_filtered("baseline")
    assert plotting.label("baseline+filter").endswith(" + filter")
    order = plotting.ordered(["fault_aware_v2", "baseline+filter", "baseline", "heuristic"])
    assert order.index("baseline+filter") == order.index("baseline") + 1
    assert plotting.linestyle("baseline+filter") != plotting.linestyle("baseline")
