# Houston, We Have a Problem 🚀

*Fault-Tolerant Lunar Landing with DQN from Scratch*

[![Python](https://img.shields.io/badge/python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A5)](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-play%20in%20your%20browser-8B5CF6)](https://egeakici.github.io/resilient-lunar-lander/)

<!-- Hero GIF: after training, `python scripts/record_media.py` writes
     results/media/baseline_landing.gif (the trained DQN agent). Swap the src below to it. -->
<p align="center">
  <img src="results/media/heuristic_landing.gif" alt="Gymnasium's heuristic controller landing between the flags" width="480"><br>
  <sub>Placeholder: Gymnasium's hand-coded heuristic controller. The trained agent's GIF replaces it after training.</sub>
</p>

<h3 align="center">
  👉 <a href="https://egeakici.github.io/resilient-lunar-lander/">Live Demo: fly the lander yourself, race the AI and break its engines</a>
</h3>

> **Status:** the code, tests and website are complete. The full trainings have not been run
> yet, so the results sections below show placeholders marked _⏳ pending_. Every number
> that appears here comes from a file in [`results/`](results/) produced by the scripts.

---

## Contents

1. [Overview and motivation](#overview-and-motivation)
2. [Environment](#environment)
3. [Method](#method)
4. [Fault injection](#fault-injection)
5. [Experiments and results](#experiments-and-results)
6. [Interactive demo](#interactive-demo)
7. [Repository structure](#repository-structure)
8. [Installation](#installation)
9. [Reproducing the results](#reproducing-the-results)
10. [Tests](#tests)
11. [Limitations and future work](#limitations-and-future-work)
12. [References](#references)
13. [License and acknowledgements](#license-and-acknowledgements)

---

## Overview and motivation

An agent learns to land a spacecraft in Gymnasium's `LunarLander-v3` with a **Deep Q-Network
written from scratch in PyTorch**, plus two well-known improvements: **Double DQN** and
**Dueling DQN**. No RL library is used: the replay buffer, the networks, the epsilon schedule,
the target network and the training loop are all implemented in [`src/lander/`](src/lander/).

Then the project asks a more interesting question: real spacecraft fail. Thrusters die,
engines sputter, sensors get noisy or lag behind. **What happens to a learned controller when
something breaks mid-flight, and can we train one that keeps landing anyway?**

The project has three parts:

1. **Ablation:** DQN vs Double vs Dueling vs Double + Dueling, 3 seeds each. The best variant
   becomes the *baseline* agent.
2. **Robustness suite:** every agent is evaluated under four fault types at five severities,
   on exactly the same seeded scenarios.
3. **Fault-aware training:** agents trained with randomly injected faults, with and without a
   short observation history, compared against the baseline.

A static website (GitHub Pages, no build step) re-implements the environment in JavaScript, so
anyone can fly the lander, watch the network's Q-values, race the AI on the same terrain and
break its engines live.

## Environment

[`LunarLander-v3`](https://gymnasium.farama.org/environments/box2d/lunar_lander/) (Box2D):

| | |
|---|---|
| **Observation** (8) | position `x, y`, velocity `vx, vy`, angle, angular velocity, left/right leg contact |
| **Actions** (4) | `0` do nothing, `1` fire left orientation thruster, `2` fire main engine, `3` fire right orientation thruster |
| **Reward** | shaping for moving towards the pad, slowing down and staying level; +10 per leg contact; −0.3 per main-engine frame, −0.03 per side-engine frame; **+100 for coming to rest, −100 for crashing** |
| **End** | crash, leaving the screen (`|x| ≥ 1`), coming to rest, or 1000 steps |

**Success** in this project means an episode return **≥ 200**. A variant is **solved** when
its mean return over **100** greedy evaluation episodes is ≥ 200. Outcome flags are computed in
[`envs/metrics.py`](src/lander/envs/metrics.py) from the environment's internal state:
`crashed` (body contact or leaving the screen), `landed` (came to rest without crashing), and
the number of main and side engine frames as a fuel metric.

## Method

### DQN

The Q-network maps an observation to one value per action, `Q(s, a)`: the expected
discounted return of taking action `a` in state `s` and acting well afterwards. It is trained
to satisfy the Bellman equation on transitions sampled from a **replay buffer**:

$$y = r + \gamma\,(1 - \text{terminated})\,\max_{a'} Q_{\bar\theta}(s', a'), \qquad
\mathcal{L}(\theta) = \text{Huber}\big(Q_\theta(s, a) - y\big)$$

- **Replay buffer:** a pre-allocated NumPy ring buffer of 100k transitions with uniform
  sampling ([`replay_buffer.py`](src/lander/agents/replay_buffer.py)).
- **Target network** `Q_θ̄`: a copy of the online network, synced every 1000 steps (soft
  updates with `tau` are also supported).
- **Epsilon-greedy exploration:** epsilon decays linearly from 1.0 to 0.05 over the first
  12% of training ([`schedules.py`](src/lander/agents/schedules.py)).
- **Correct bootstrapping:** only `terminated` stops bootstrapping. When an episode is cut by
  the time limit (`truncated`), the target still bootstraps from the next state. A unit test
  checks this.
- Adam, gradient-norm clipping at 10, one gradient step every 4 environment steps.

### Double DQN

The `max` in the target overestimates Q-values, because noise in the estimates is maximised.
Double DQN lets the **online** network choose the next action and the **target** network
evaluate it:

$$y = r + \gamma\,(1 - \text{terminated})\,Q_{\bar\theta}\big(s', \arg\max_{a'} Q_\theta(s', a')\big)$$

### Dueling DQN

The network splits into a state-value stream `V(s)` and an advantage stream `A(s, a)`,
combined as

$$Q(s, a) = V(s) + A(s, a) - \tfrac{1}{|\mathcal{A}|}\textstyle\sum_{a'} A(s, a')$$

so the value of a state can be learned even from actions that are rarely taken.

Hyperparameters live in [`configs/base.yaml`](configs/base.yaml) (MLP 256-256, lr 6.3e-4,
γ = 0.99, batch 128, 500k steps).

## Fault injection

Each fault is a Gymnasium wrapper ([`envs/faults.py`](src/lander/envs/faults.py)). A fault
switches on at a random step in `[0, 150]`, so it usually hits **mid-flight**. Severity is a
number in `[0, 1]`. Faults never change the reward and never tell the agent that something
broke.

| Fault | Kind | When active | Severity mapping |
|---|---|---|---|
| **Side engine failure** | action | the left or right thruster command is replaced by "do nothing" | probability that the thruster fails on a given step (1.0 = dead) |
| **Main engine sputter** | action | the main engine misfires with probability `p` | `p = 0.8 × severity` (capped: no lander can land without a main engine) |
| **Sensor noise** | observation | Gaussian noise on the 6 continuous observations (leg flags untouched) | `σ = 0.5 × severity`, in observation units |
| **Sensor delay** | observation | the agent sees the observation from `k` steps ago | `k = round(10 × severity)` |
| **Random faults** | composite (training) | each episode samples one of the above (or none, p = 0.3) with severity `U[0.25, 1]` | |

Action 1 pushes the lander towards −x and rotates it counter-clockwise; a unit test checks the
direction, and the website maps the ← key to it.

The **robustness suite** ([`configs/faults/suite.yaml`](configs/faults/suite.yaml)) evaluates
every agent on 4 fault types × 5 severities × **100 episodes**, with a fixed list of seeds.
The seed fixes the terrain, the initial push, the fault onset and the failing side, so every
agent faces exactly the same scenarios.

**Fault-aware agents** use the best ablation variant (read automatically from
`results/baseline_selection.json`) and are trained for 1M steps under random faults:

- **A. baseline:** trained without faults (from the ablation).
- **B. fault-aware:** trained with random faults, 8-dimensional observation.
- **C. fault-aware + history:** trained with random faults and the last 4 observations stacked
  (32 inputs), so the network can notice that its actions stopped having the usual effect.

## Experiments and results

All tables and figures are regenerated with `python scripts/make_plots.py` from the logs in
`runs/`. Plain-language findings, with numbers, are written to
`results/summary.md`.

### Reference agents

100 episodes each, seeds 2000000–2000099, no faults ([`results/baselines.md`](results/baselines.md)):

| Agent | Mean return | Std | Success (≥ 200) | Landed | Crashed |
|---|---:|---:|---:|---:|---:|
| Random | −196.1 | 113.3 | 0% | 0% | 100% |
| Heuristic (Gymnasium's hand-coded controller) | 215.3 | 133.8 | 85% | 86% | 12% |

### Ablation: DQN vs Double vs Dueling

_⏳ pending: produced by `run_ablation.py` → `select_baseline.py` → `make_plots.py`._

| Variant | Final mean ± std (100 ep.) | Seeds solved | Steps to 200 | Wall-clock |
|---|---|---|---|---|
| DQN | ⏳ | ⏳ | ⏳ | ⏳ |
| Double | ⏳ | ⏳ | ⏳ | ⏳ |
| Dueling | ⏳ | ⏳ | ⏳ | ⏳ |
| Double + Dueling | ⏳ | ⏳ | ⏳ | ⏳ |

Full table: `results/ablation_summary.md`. Selected baseline: `results/baseline_selection.json`.

<!-- After training these images exist:
![Learning curves](results/figures/ablation_learning_curves.png)
![Final performance](results/figures/ablation_final_performance.png)
-->

### Robustness under faults

_⏳ pending: produced by `run_fault_suite.py` → `make_plots.py`._

Figures written to `results/figures/`: one degradation plot per fault type
(`degradation_side_engine.png`, `degradation_main_sputter.png`, `degradation_sensor_noise.png`,
`degradation_sensor_delay.png`; success rate vs severity with 95% Wilson intervals) and a
heatmap of success rate over fault type × severity (`fault_heatmap.png`). Long-format data:
`results/fault_suite.csv`; summary: `results/fault_suite_summary.md`.

### Fault-aware training

_⏳ pending: produced by `train_fault_aware.py` → `run_fault_suite.py` → `make_plots.py`._

Figures: A vs B vs C degradation curves (`fault_aware_comparison.png`), robustness gain over
the baseline (`robustness_gain.png`), clean (no-fault) performance (`clean_performance.png`)
and training curves (`fault_aware_learning_curves.png`). Robustness may cost some clean
performance; `results/summary.md` reports both.

### Key findings

_⏳ pending: copied from `results/summary.md` after the experiments._

## Interactive demo

**[egeakici.github.io/resilient-lunar-lander](https://egeakici.github.io/resilient-lunar-lander/)**
(source in [`docs/`](docs/)): plain HTML, CSS and JavaScript modules, physics by
[planck.js](https://piqnt.com/planck.js/) (vendored, MIT), no framework and no build step.

- **Play:** fly the lander yourself. `↑`/`W` main engine, `←`/`A` and `→`/`D` side thrusters,
  `R` restart, `Space` pause; touch buttons on mobile.
- **Watch the AI:** pick an agent, in live mode (the network runs in your browser) or replay
  mode (episodes recorded in Python), with a live bar chart of the four Q-values.
- **Human vs AI:** you and the AI land on the same seeded terrain at the same time. A local
  scoreboard is kept in `localStorage`.
- **Fault Lab:** kill an engine, make the main engine sputter, or add sensor noise and delay
  while the AI is flying, and compare agents.
- **Results** and **How it works:** the figures and findings, plus a friendly explanation.

**Faithful port.** [`docs/js/env/lunarLander.js`](docs/js/env/lunarLander.js) ports
`lunar_lander.py` line by line: constants, terrain, initial push, observation normalisation,
reward and termination. The parity test ([`tests/web_parity/`](tests/web_parity/)) replays
Python-recorded scenarios in Node and compares observations step by step. Free flight matches
to about 1e-7. Box2D (pybox2d) computes in float32 and planck.js in float64, so trajectories
drift apart slowly after the legs hit their joint limits and diverge after ground contact,
which amplifies tiny differences. The test therefore compares the first 100 steps up to first
ground contact. Statistically the two match: over 300 episodes Gymnasium's heuristic
controller lands about as often in JS as in Python (the test checks the landed rate and the
mean return within tolerances). After training,
`tests/web_parity/compare_agents.py` runs every exported network for 100 episodes in both
environments and writes `docs/models/js_parity.json`. The site labels live mode
"experimental" for any agent whose JS success rate is more than 10 points below Python's;
replay mode always shows real Python episodes.

### Deploying the site

GitHub → **Settings → Pages → Source: "Deploy from a branch" → `main` / `/docs`**. To preview
locally: `python -m http.server -d docs` and open <http://localhost:8000>. (ES modules do not
load from `file://`.)

## Repository structure

```
resilient-lunar-lander/
├── configs/                  # YAML configs: base, quick, ablation/*, faults/*
├── src/lander/
│   ├── config.py             # dataclass configs, YAML `extends`, CLI overrides
│   ├── envs/                 # make_env, metrics, fault wrappers, observation history
│   ├── agents/               # networks, replay buffer, schedules, DQN agent, baselines
│   ├── training/             # trainer (resumable, tqdm), parallel runner
│   ├── evaluation/           # evaluation, aggregation and CIs, fault suite, figures, report
│   ├── export/               # weights → JSON, replays → JSON (for the website)
│   └── utils/                # seeding, logging, plotting, video, strict JSON
├── scripts/                  # command-line entry points (all support --help)
├── tests/                    # pytest, plus tests/web_parity/ (Node vs Python)
├── models/                   # selected checkpoints (baseline, fault_aware, fault_aware_history)
├── results/                  # aggregated tables, figures, GIFs, summary.md
├── runs/                     # raw per-run logs and checkpoints (gitignored)
└── docs/                     # GitHub Pages website
```

Each training run writes to `runs/<experiment>/<variant>/seed_<n>/`: the resolved
`config.yaml`, `metrics.csv` (one row per episode), `eval.csv` (periodic evaluations),
`best.pt`, `last.pt`, `resume.pt` and, when finished, `final_eval.json`.

## Installation

Requires **Python 3.10–3.12** (3.11 recommended). Avoid Python 3.13, because Box2D wheels may
be missing for it. Recent Gymnasium versions install Box2D from prebuilt wheels. If pip falls
back to building it from source, it needs **SWIG**, which is why SWIG is installed first below.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install swig
pip install -r requirements.txt
pip install -e .
```

If a Box2D build fails with a compiler error, install the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++" workload) and run `pip install -r requirements.txt` again.
If script activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once.

### macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install swig            # or: brew install swig
pip install -r requirements.txt
pip install -e .
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install swig            # or: sudo apt install swig build-essential python3-dev
pip install -r requirements.txt
pip install -e .
```

### Verify the installation

```bash
python scripts/check_env.py   # creates LunarLander-v3 and runs one random episode
pytest                        # unit tests (the web parity tests also need Node.js 18+)
```

## Reproducing the results

The whole pipeline is one command: `bash scripts/run_all.sh` (Linux/macOS) or
`.\scripts\run_all.ps1` (Windows). Both accept a worker count (`WORKERS=4` /
`-Workers 4`) and a reduced-step profile (`QUICK=1` / `-Quick`). Step by step:

```bash
# 1. Reference agents (about 1 min)
python scripts/evaluate.py --agent random --agent heuristic --episodes 100 \
    --out results/baselines.csv --summary-out results/baselines.md

# 2. Optional sanity run: a single DQN training (500k steps)
python scripts/train.py --config configs/ablation/dqn.yaml --seed 0

# 3. Round 1: ablation, 4 variants x 3 seeds (500k steps each)
python scripts/run_ablation.py --workers 4

# 4. Pick the best variant -> models/baseline.pt + results/baseline_selection.json
python scripts/select_baseline.py

# 5. Round 2: fault-aware agents B and C, 3 seeds each (1M steps each);
#    reads results/baseline_selection.json and writes models/fault_aware*.pt
python scripts/train_fault_aware.py --workers 4

# 6. Robustness suite for all agents (cached per cell, resumable)
python scripts/run_fault_suite.py --workers 4

# 7. Figures, tables and results/summary.md
python scripts/make_plots.py

# 8. GIFs, website export and JS parity report
python scripts/record_media.py
python scripts/export_web.py
python tests/web_parity/compare_agents.py
```

**Runtimes.** These are estimates from short runs on a laptop CPU (Intel i7-1355U, about 450
environment steps per second per process with one torch thread). A 500k-step run takes
roughly 20–30 minutes on its own. Parallel processes are each somewhat slower, so the
12-run ablation takes about 1.5–2.5 hours with 4 workers, and the six 1M-step fault-aware runs
about 2–3 hours. The fault suite (5 agents × 20 cells × 100 episodes) takes tens of minutes.
A GPU is not needed: the networks are small, and `device: auto` can be set if one is
available.

**Less time?** Add `--quick` to `run_ablation.py` / `train_fault_aware.py` (200k / 400k
steps, from [`configs/quick.yaml`](configs/quick.yaml) and
[`configs/faults/quick.yaml`](configs/faults/quick.yaml)). Results will be weaker.

**Resuming.** Every training run saves a full resume state (networks, optimizer, replay
buffer, RNG states) at each evaluation. Re-running the same command continues interrupted
runs and skips finished ones (`final_eval.json` exists). `--force` restarts from scratch.

**Configuration.** A config can `extends` another and only states what differs; several
`--config` files are merged in order, and any value can be overridden:

```bash
python scripts/train.py --config configs/ablation/dqn.yaml --config configs/quick.yaml \
    --seed 0 --set agent.learning_rate=1e-3
```

## Tests

```bash
pytest           # all tests
ruff check .     # lint
```

The tests cover configs and merging, seeding determinism, the CSV logger and resume
truncation, the env factory and metrics wrapper (including the thruster direction), the replay
buffer (wraparound, shapes), network shapes and the dueling aggregation, `terminated` vs
`truncated` targets, epsilon schedules, save/load round trips, trainer smoke runs with resume
and skip, every fault wrapper (side failure blocks the right action, sputter rate ≈ `p`,
noise leaves leg flags untouched, delay returns the right past observation, onset timing, info
keys), aggregation and confidence intervals, weight export (the NumPy forward pass of the JSON
matches PyTorch), replay export and the JavaScript port (step-by-step physics parity,
heuristic landing statistics, JS faults and determinism; skipped if Node.js is missing).

## Limitations and future work

- **Compute budget:** 3 seeds per variant is the minimum for a mean and spread; confidence
  intervals over 3 seeds are wide.
- **Discrete actions:** sputter is modelled as random misfires because the action space is
  discrete. The continuous `LunarLander` variant would allow partial thrust loss.
- **No fault signal:** agents are never told that a fault is active. Giving them a diagnosis
  input, or using recurrent networks instead of a fixed 4-step history, are natural next
  steps.
- **Sim-to-sim gap in the browser:** float32 Box2D vs float64 planck.js makes long JS
  trajectories differ slightly from Python; replay mode shows the exact Python episodes.
- **Further ideas:** prioritized replay, n-step returns, distributional RL, curriculum over
  fault severity.

## References

- V. Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518,
  529–533, 2015.
- H. van Hasselt, A. Guez, D. Silver, "Deep Reinforcement Learning with Double Q-learning",
  *AAAI*, 2016.
- Z. Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning", *ICML*,
  2016.
- Gymnasium documentation:
  [Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/).
- [planck.js](https://github.com/piqnt/planck.js), a JavaScript rewrite of Box2D (MIT).

## License and acknowledgements

Released under the [MIT License](LICENSE). The environment is Gymnasium's `LunarLander-v3`
(Farama Foundation, MIT); the website uses planck.js (MIT, see
[`docs/vendor/`](docs/vendor/)).

Made by [Your Name] for [Course Name].
