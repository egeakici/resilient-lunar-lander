# Houston, We Have a Problem 🚀

*Fault-Tolerant Lunar Landing with DQN from Scratch*

**Course:** CMP4501 · **Semester:** Fall 2026 · **Group:** 17 · **Environment:** LunarLander-v3

### Team Members

| Full Name | Student ID |
|---|---|
| Yasin Ege Akıcı | 2364916 |
| Ali Gökmen Kudaş | 2367122 |
| Amirhassan Kolahi Avval | 2284195 |

[![Python](https://img.shields.io/badge/python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A5)](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-play%20in%20your%20browser-8B5CF6)](https://egeakici.github.io/resilient-lunar-lander/)

<p align="center">
  <img src="results/media/baseline__clean.gif" alt="The trained DQN agent landing between the flags" width="480"><br>
  <sub>The trained DQN baseline on its representative showcase episode (it lands all 10 showcase episodes). Further down: what happens when its engines and sensors break.</sub>
</p>

<h3 align="center">
  👉 <a href="https://egeakici.github.io/resilient-lunar-lander/">Live Demo: fly the lander yourself, race the AI and break its engines</a>
</h3>

> **Status:** complete. All three rounds (ablation, fault-aware v1, diagnosis and v2) are
> trained and evaluated. **Short answer:** no agent dominates. Robustness to one fault type
> costs robustness to another, and no agent beats the fault-free baseline in any cell where a
> fault is clearly survivable. Every number here comes from a file in [`results/`](results/)
> produced by the scripts.

---

## Contents

1. [Overview and motivation](#overview-and-motivation)
2. [Environment](#environment)
3. [Method](#method)
4. [Reward and Penalty Design](#reward-and-penalty-design)
5. [Exploration Strategy](#exploration-strategy)
6. [Fault injection](#fault-injection)
7. [Experiments and results](#experiments-and-results)
8. [Training Progress Videos](#training-progress-videos)
9. [Interactive demo](#interactive-demo)
10. [Repository structure](#repository-structure)
11. [Installation](#installation)
12. [Reproducing the results](#reproducing-the-results)
13. [Tests](#tests)
14. [Limitations and future work](#limitations-and-future-work)
15. [References](#references)
16. [License and acknowledgements](#license-and-acknowledgements)

---

## Overview and motivation

An agent learns to land a spacecraft in Gymnasium's `LunarLander-v3` with a **Deep Q-Network
written from scratch in PyTorch**, plus two well-known improvements: **Double DQN** and
**Dueling DQN**. No RL library is used: the replay buffer, the networks, the epsilon schedule,
the target network and the training loop are all implemented in [`src/lander/`](src/lander/).

Then the project asks a more interesting question: real spacecraft fail. Thrusters die,
engines sputter, sensors get noisy or lag behind. **What happens to a learned controller when
something breaks mid-flight, and can we train one that keeps landing anyway?**

The project has four parts:

1. **Ablation:** DQN vs Double vs Dueling vs Double + Dueling, 3 seeds each. The best variant
   becomes the *baseline* agent.
2. **Robustness suite:** every agent is evaluated under four fault types at five severities,
   on exactly the same seeded scenarios.
3. **Fault-aware training v1:** agents trained from scratch with randomly injected faults,
   with and without a short observation history. They did not beat the baseline overall.
4. **Diagnosis and v2:** why v1 failed (hopeless training faults, noisy checkpoint selection,
   lost clean skill), and v2 agents fine-tuned from the baseline on survivable faults with a
   severity curriculum and robust checkpoint selection (one variant also had a memory of its
   recent observations and actions, and found no improvement); plus a simple sensor filter
   usable by any agent.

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

## Reward and Penalty Design

The project preserves Gymnasium's original `LunarLander-v3` reward function.
**No custom reward shaping or penalties were added.** The following details expand the
reward summary in [Environment](#environment), following the
[Gymnasium source](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py)
and [environment documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/).

For the true environment state $s=(x,y,v_x,v_y,\theta,\omega,c_L,c_R)$, the shaping potential is

$$
\Phi(s)=-100\sqrt{x^2+y^2}-100\sqrt{v_x^2+v_y^2}
-100\lvert\theta\rvert+10c_L+10c_R.
$$

Here $x,y$ are the normalized position relative to the pad's center and landing height,
$v_x,v_y$ are scaled velocities, $\theta$ is tilt in radians, and $c_L,c_R$ indicate leg
contact. The agent's possibly corrupted sensor readings are not used to calculate this
potential. For an ordinary transition, with the action actually executed by the environment,

$$
r_t=\Phi(s_{t+1})-\Phi(s_t)
-0.30\,\mathbf{1}[a_t^{\mathrm{exec}}=2]
-0.03\,\mathbf{1}[a_t^{\mathrm{exec}}\in\{1,3\}].
$$

| Component | Original reward term | Purpose and interpretation |
|---|---|---|
| Position / distance | $-100\sqrt{x^2+y^2}$ in $\Phi$ | Moving closer to the landing target increases the potential; moving away decreases it. |
| Velocity | $-100\sqrt{v_x^2+v_y^2}$ in $\Phi$ | Slowing down earns shaping reward and supports a controlled touchdown. |
| Angle / stability | $-100\lvert\theta\rvert$ in $\Phi$ | Becoming upright earns shaping reward. There is no separate angular-velocity penalty. |
| Leg contact | $10c_L+10c_R$ in $\Phi$ | Gaining contact earns 10 per leg; losing contact removes 10. Continuous contact does not earn another 10 every frame. |
| Main engine fuel | $-0.30$ per executed firing step | Encourages fuel economy. |
| Side engine fuel | $-0.03$ per executed firing step | Discourages unnecessary orientation thrust. |
| Coming to rest / landing | $+100$ terminal override | Applied when Box2D puts the lander body to sleep; the check does not require being between the flags. |
| Crash / horizontal out of bounds | $-100$ terminal override | Body contact sets `game_over`; leaving the viewport is detected by $\lvert x\rvert\ge1$. Leg contact alone is allowed. |

The shaping terms enter through their **change**, rather than their absolute value each
step. Gymnasium initializes the previous potential during reset. On a terminal step,
the $-100$ crash/exit or $+100$ rest reward **replaces** that step's shaping and fuel reward.
The rest check runs last, so it would override a simultaneous crash condition; the project's
outcome flags conservatively count that case as a crash, as documented in
[`metrics.py`](src/lander/envs/metrics.py). Reaching the 1000-step time limit truncates an
episode without adding a crash penalty.

Keeping this reward unchanged gives the algorithms a consistent optimization objective
and a fair comparison. It isolates the effects of fault injection and different training
strategies, avoiding reward changes as a confounding factor. The
[fault wrappers](src/lander/envs/faults.py) modify observations or executed actions and pass
the environment reward through unchanged. Faults can still change the trajectory and fuel
use, and therefore the rewards received.

**Reward versus checkpoint selection.** v2's robustness score is the mean landed rate
over eight validation fault cells, with at least 95% clean success required for eligibility.
It ranks checkpoints; it is not a per-step reward and is not substituted into the DQN
updates. See the existing [v2 selection explanation](#round-3--v2-fine-tuning-on-survivable-faults)
and [`validation.py`](src/lander/training/validation.py).

## Exploration Strategy

All DQN variants use **epsilon-greedy** exploration. At environment step $t$, the agent
explores by sampling an action uniformly with probability $\epsilon(t)$; otherwise it
exploits the current network's highest Q-value:

$$
a_t=
\begin{cases}
\text{Uniform}(\mathcal{A}), & \text{with probability }\epsilon(t),\\
\arg\max_{a\in\mathcal{A}}Q_\theta(s_t,a), & \text{with probability }1-\epsilon(t).
\end{cases}
$$

The exploratory action may also happen to be the greedy action. The implementation in
[`dqn.py`](src/lander/agents/dqn.py) uses the linear schedule in
[`schedules.py`](src/lander/agents/schedules.py):

$$
D=\left\lfloor\text{exploration\_fraction}\times\text{total\_steps}\right\rfloor,
\qquad
\epsilon(t)=\epsilon_i+(\epsilon_f-\epsilon_i)\min\!\left(\frac{t}{D},1\right),\quad t\ge0.
$$

After $D$ environment steps, epsilon stays at its final value. The resolved, unchanged
configuration values are:

| Training approach | Initial epsilon | Final epsilon | Decay duration | Training budget | Configuration |
|---|---:|---:|---:|---:|---|
| Baseline DQN | 1.00 | 0.05 | 60,000 steps | 500,000 steps | [`dqn.yaml`](configs/ablation/dqn.yaml), inherits [`base.yaml`](configs/base.yaml) |
| Fault-aware v1 | 1.00 | 0.05 | 120,000 steps | 1,000,000 steps | [`fault_aware.yaml`](configs/faults/fault_aware.yaml) |
| Fault-aware v1 + history | 1.00 | 0.05 | 120,000 steps | 1,000,000 steps | [`fault_aware_history.yaml`](configs/faults/fault_aware_history.yaml), inherits v1 |
| Fault-aware v2 | 0.10 | 0.02 | 100,000 steps | 400,000 steps | [`fault_aware_v2.yaml`](configs/faults/fault_aware_v2.yaml) |
| Fault-aware v2 + memory | 0.10 | 0.02 | 100,000 steps | 400,000 steps | [`fault_aware_v2_memory.yaml`](configs/faults/fault_aware_v2_memory.yaml), inherits v2 |

Training from scratch starts with high exploration because the initial network has no
useful landing policy: varied actions provide experience for the replay buffer. Exploration
then decreases as the network learns. Fine-tuning starts from the trained baseline and uses
less exploration to collect mostly competent flights while still trying alternatives under
faults. Its step counter and epsilon schedule start afresh.

All five configurations use `learning_starts: 10000`. This delays gradient updates, but
epsilon already decays from step zero; it does not impose a separate fully random warm-up.
Evaluation calls `act(..., explore=False)`, so it always uses greedy action selection,
independent of the saved training epsilon. Fixed seeds make policy comparisons reproducible.

**Epsilon decay and fault severity are separate schedules.** Epsilon controls action
randomness. v2's severity curriculum changes the faults encountered: the maximum severity
increases from 0.2 to each fault type's cap over the first half of training (200,000 steps),
applied at episode resets. Its epsilon decay ends at 100,000 steps. Changing fault difficulty
does not change epsilon or the reward function.

![Exploration schedules from the original configurations](results/figures/exploration_schedule.png)

The independent [`plot_exploration_schedule.py`](scripts/plot_exploration_schedule.py)
loads the actual configurations and schedule implementation. History and memory curves
coincide with their respective parent schedules. To regenerate without overwriting the
submitted figure, use a fresh output path:

```bash
python scripts/plot_exploration_schedule.py --output results/figures/exploration_schedule_reproduced.png
```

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
| **Random faults** | composite (training) | each episode samples one of the above, or none | v1: none with p = 0.3, severity `U[0.25, 1]`; v2: none with p = 0.4, severity capped per type with a curriculum ([v2](#round-3--v2-fine-tuning-on-survivable-faults)) |

Action 1 pushes the lander towards −x and rotates it counter-clockwise; a unit test checks the
direction, and the website maps the ← key to it.

The **robustness suite** ([`configs/faults/suite.yaml`](configs/faults/suite.yaml)) evaluates
every agent on 4 fault types × 5 severities × **100 episodes**, with a fixed list of seeds.
The seed fixes the terrain, the initial push, the fault onset and the failing side, so every
agent faces exactly the same scenarios.

**Agents.** All use the architecture of the best ablation variant (read automatically from
`results/baseline_selection.json`):

- **A. baseline:** trained without faults (from the ablation).
- **B. fault-aware (v1):** trained from scratch for 1M steps with random faults, 8 inputs.
- **C. fault-aware + history (v1):** the same with the last 4 observations stacked (32
  inputs), so the network can notice that its actions stopped having the usual effect.
- **D. v2 fine-tuned:** fine-tuned from A on survivable faults, see
  [round 3](#round-3--v2-fine-tuning-on-survivable-faults).
- **E. v2-memory (no improvement found = baseline):** the same with the last 8 observations
  and the last 8 actions (96 inputs). No fine-tuned checkpoint passed the selection, so the
  promoted model is the baseline itself ([details](#v2-memory-no-improvement-found--baseline)).
- Any agent can also look through the **sensor filter** (`+filter`), see [below](#sensor-filter).

## Experiments and results

All tables and figures are regenerated with `python scripts/make_plots.py` from the logs in
`runs/` and the files in `results/`. Plain-language findings, with numbers, are written to
[`results/summary.md`](results/summary.md); the per-cell statistics, the pooled comparisons,
the recoverability classes and the physics checks are in
[`results/fault_analysis.md`](results/fault_analysis.md).

**The story in one paragraph.** A plain DQN learned to land reliably; Double and Dueling DQN
gave no significant gain (round 1). Under faults the baseline copes well with a dead side
thruster but never lands under sensor noise (round 2). The first fault-aware agents (**v1**),
trained from scratch with random faults, traded one robustness for another: significantly
better under sensor noise, significantly worse with a dead side thruster and a strong sputter,
and one of them lost a fifth of its clean success. The diagnosis found that a large share of
their training faults could not be survived at all. **v2** fine-tuned the baseline on
survivable faults with robust checkpoint selection: it kept the clean task and improved the
validation score on every seed, but lost all noise robustness, and its overall gain in the
fault suite is small (significant only under the strongest sensor delay). The memory variant
found no improvement, and the sensor filter helps the hand-written controller, not the
networks. **No single agent dominates.**

### Reference agents

100 episodes each, seeds 2000000–2000099, no faults ([`results/baselines.md`](results/baselines.md)):

| Agent | Mean return | Std | Success (≥ 200) | Landed | Crashed |
|---|---:|---:|---:|---:|---:|
| Random | −196.1 | 113.3 | 0% | 0% | 100% |
| Heuristic (Gymnasium's hand-coded controller) | 215.3 | 133.8 | 85% | 86% | 12% |

### Round 1 – Ablation: DQN vs Double vs Dueling

4 variants × 3 seeds × 500k steps; final evaluation of each run's `best.pt` on 100 greedy
episodes ([`results/ablation_summary.md`](results/ablation_summary.md),
[`results/ablation_tests.md`](results/ablation_tests.md)):

| Variant | Final return, mean ± std over seeds | 95% CI ± | Success | Seeds solved | Steps to 200 | Δ vs DQN | p (permutation) |
|---|---|---:|---:|---:|---:|---:|---:|
| DQN | 268.2 ± 8.0 | 19.8 | 95% | 3/3 | 143k | – | – |
| Double | 256.3 ± 15.7 | 39.0 | 91% | 3/3 | 157k | −11.9 | 0.30 |
| Dueling | 270.7 ± 2.6 | 6.4 | 95% | 3/3 | 167k | +2.4 | 0.90 |
| Double + Dueling | 266.7 ± 5.3 | 13.2 | 92% | 3/3 | 153k | −1.5 | 0.70 |

**Double and Dueling DQN gave no significant gain.** All four variants solve the task with
every seed. The differences are smaller than the spread between seeds, and the exact
permutation test on the per-seed returns finds nothing (p ≥ 0.30). With 3 seeds per variant
the smallest attainable p-value is 0.1, so this budget could only have revealed a very large
effect. The selection rule ([`results/baseline_selection.json`](results/baseline_selection.json))
treats means within 5 points as a tie and breaks it by seeds reaching 200, then by steps to
200, so **plain DQN** (fastest to 200) became the baseline (seed 2, final mean return 274.3).

Why the extensions do not pay off here is a matter of interpretation, not something these runs
test. LunarLander has only 4 actions and a dense, well-shaped reward, and the target network
and the Huber loss already damp the overestimation that Double DQN corrects. Dueling helps
most when many actions have nearly the same value, which matters less with 4 actions. And
plain DQN already lands close to the task's ceiling, leaving little room to improve.

![Ablation learning curves](results/figures/ablation_learning_curves.png)
![Ablation final performance](results/figures/ablation_final_performance.png)

### Round 2 – How the baseline copes with faults

Fault suite: 4 fault types × severities 0.25–1.0 × **100 episodes** on the same seeds for every
agent. **Success** = return ≥ 200, **landed** = came to rest without crashing; the figures
show 95% Wilson intervals. The baseline lands **100%** of fault-free suite episodes.

| Baseline, success / landed | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| Side-engine failure | 100% / 100% | 98% / 98% | 92% / 92% | 86% / 87% |
| Main-engine sputter | 83% / 83% | 34% / 34% | 15% / 15% | 9% / 9% |
| Sensor noise | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |
| Sensor delay | 96% / 96% | 79% / 82% | 30% / 33% | 4% / 5% |

A dead side thruster barely matters, because the other thruster and the main engine
compensate. But even mild sensor noise (σ = 0.125) stops the baseline from landing at all.
At that level 87% of its episodes run into the 1000-step time limit (it hovers and never
commits to touching down) and 13% end in a crash (outcome table in
[`results/fault_analysis.md`](results/fault_analysis.md)).

![Degradation under sensor noise](results/figures/degradation_sensor_noise.png)
![Fault heatmap](results/figures/fault_heatmap.png)

More: `degradation_side_engine.png`, `degradation_main_sputter.png`,
`degradation_sensor_delay.png` in [`results/figures/`](results/figures/).

### Round 2 – Fault-aware agents v1: a trade-off, not an improvement

**B** (8 inputs) and **C** (last 4 observations, 32 inputs) were trained **from scratch** for
1M steps under random faults (no fault in 30% of the episodes, otherwise one of the four types
with severity U[0.25, 1]). Mean over severities 0.25–1.0, success / landed
([`results/summary.md`](results/summary.md)):

| Fault | A: baseline | B: fault-aware | C: fault-aware + history |
|---|---|---|---|
| Side-engine failure | 94% / 94% | 70% / 82% | 76% / 76% |
| Main-engine sputter | 35% / 35% | 26% / 29% | 26% / 26% |
| Sensor noise | 0% / 0% | 24% / 25% | 31% / 33% |
| Sensor delay | 52% / 54% | 58% / 63% | 53% / 54% |
| **No fault** | 100% / 100% | 81% / 91% | 97% / 97% |

Averages hide the details, so every faulty cell is compared with the baseline on the same
seeds (paired exact McNemar test, Holm-corrected within each agent;
[`results/fault_comparisons.csv`](results/fault_comparisons.csv)). On the landed rate:

- **B** is significantly better under sensor noise 0.25 and 0.5 (+48 and +44 points) and
  significantly worse with a dead side thruster (1.0: −27) and sputter 0.75 (−15). It also
  loses success (return ≥ 200) in all four side-engine cells, and its **clean success drops to
  81%**.
- **C** is significantly better at **every** sensor-noise severity (+66, +31, +20, +14 points)
  and at sensor delay 1.0 (+19), and significantly worse with a dead side thruster (1.0: −47)
  and sputter 0.75 (−15).

v1 learned something real, noise robustness that the baseline completely lacks, but paid for
it with the side engine and the sputter, and B paid on the clean task as well.

**One cause: many training episodes could not be survived.** v1 drew severities uniformly up
to 1.0 for every fault type. Measured against the highest severity per type that some agent
survives (the caps, [below](#unrecoverable-faults)), **42%** of v1's faulty training episodes
(29% of all its episodes) were beyond the caps used for v2. Against the caps recomputed on the
final suite the figure is still **25%** (18% of all episodes)
([`results/fault_analysis.md`](results/fault_analysis.md), "v1 training episodes above the
caps"). In those episodes every action ends in a crash, so the only lesson is that nothing
works. The other causes are in the [diagnosis](#diagnosis-why-v1-failed).

![Baseline vs fault-aware agents](results/figures/fault_aware_comparison.png)
![Robustness gain over the baseline](results/figures/robustness_gain.png)
![Clean performance](results/figures/clean_performance.png)

### Unrecoverable faults

A cell is **recoverable** if the best non-random agent (including the heuristic and the
`+filter` variants) lands ≥ 80% of its episodes, **partial** if ≥ 30%, and **unrecoverable**
below that ([`results/fault_recoverability.json`](results/fault_recoverability.json)):

| | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| Side-engine failure | recoverable (100%) | recoverable (98%) | recoverable (92%) | recoverable (87%) |
| Main-engine sputter | recoverable (86%) | partial (43%) | partial (31%) | **unrecoverable** (25%) |
| Sensor noise | partial (76%) | partial (44%) | **unrecoverable** (20%) | **unrecoverable** (14%) |
| Sensor delay | recoverable (96%) | recoverable (92%) | partial (55%) | partial (32%) |

<sub>Best landed rate in brackets. Sputter 0.75 and delay 1.0 were unrecoverable before the
v2 and `+filter` agents were added. `heuristic+filter` (31%) and v2 (32%) lifted them just
over the 30% line, which is why the v2 training caps (sputter 0.5, delay 0.75) are lower
than the caps recomputed now (sputter 0.75, delay 1.0).</sub>

**Sputter is a matter of physics.** With the main engine commanded on *every* step, the
lander's mean vertical acceleration is +7.38 without a fault, +3.75 at sputter 0.25 and +0.19
at 0.5 (barely able to hover). At 0.75 it is **−3.56** and at 1.0 **−6.64** (gravity is −10).
From sputter 0.75 on, the lander keeps accelerating downwards even at full throttle, so once
the fault is active it cannot stop its descent. The suite confirms it: at sputter ≥ 0.75, the
heuristic lands 1% of the episodes where the fault starts by step 100, and 64% of those where
it starts later, when the lander is already low and slow; the baseline lands 1% and 31%.
Every one of these landings happened with the fault already active.

Under strong noise the information is simply gone: at σ = 0.375 and above, the position and
velocity readings are dominated by noise, and no controller here lands more than 20%.

### Diagnosis: why v1 failed

1. **Many training faults were hopeless**: 25–42% of v1's faulty training episodes (see
   above).
2. **Checkpoints were picked on a noisy signal.** v1 kept the checkpoint with the best mean
   return over the same 10 seeded random-fault evaluation episodes. Those seeds give 2
   episodes without a fault, 4 side-engine failures, 2 sputters, 2 sensor-noise episodes (both
   above the noise cap) and no sensor delay at all: far too few and too lopsided to rank
   checkpoints, scored by a return that rewards fuel saving as much as landing.
3. **Training from scratch cost clean skill.** B ends at 81% clean success versus the
   baseline's 100%; the faults made the basic task harder to learn.
4. **Averages hid real gains.** The noise gains are large and significant; a better method
   should keep them without the losses.

### Round 3 – v2: fine-tuning on survivable faults

| Change | Why |
|---|---|
| **Fine-tune from `models/baseline.pt`** (online and target network), ε from 0.1 to 0.02 | Start from a policy that already lands 100%, explore only a little |
| **lr 3e-5, target sync every 4000 steps** (baseline: 6.3e-4 / 1000) | At 1e-4 the fine-tuned policy lost the clean task, once collapsing to 0% (hovering); see [`configs/faults/finetune_stability.md`](configs/faults/finetune_stability.md) |
| **40% clean episodes** (`p_none = 0.4`) | Keep clean flights in the replay buffer |
| **Severity caps** side 1.0, sputter 0.5, noise 0.5, delay 0.75 | The highest suite severity before the first unrecoverable cell, per fault type, at the time (diagnosis 1) |
| **Curriculum**: the maximum severity rises linearly from 0.2 to each cap over the first half of training | Easy faults first, while the policy is still close to the baseline |
| **Robust checkpoint selection** on a fixed validation set | Replaces the noisy return-based selection (diagnosis 2) |

**Validation set and robustness score** ([`training/validation.py`](src/lander/training/validation.py)):
50 clean episodes plus 30 episodes in each of 8 recoverable or partial cells (side engine 0.5
and 1.0, sputter 0.25 and 0.5, noise 0.25 and 0.5, delay 0.5 and 0.75), on seeds 4000000+
that are disjoint from the fault suite and every other evaluation. **Robustness score** = mean
landed rate over the 8 fault cells. A checkpoint is **eligible** only if its clean success
stays ≥ 95%, so robustness cannot be bought with the clean task. The best eligible checkpoint
wins, and step 0 (the baseline itself) is always a candidate. The chosen checkpoint is
re-checked on a second, fresh validation seed set; among the 3 seeds, the best fresh score
with clean success ≥ 95% is promoted.

**D. v2 fine-tuned** (`fault_aware_v2`) has 8 inputs. **E. v2-memory**
(`fault_aware_v2_memory`) also sees its last **8 observations and the one-hot actions it
chose** (96 inputs), so it could notice "I fired the left thruster and nothing happened". The
baseline's weights go into its newest-observation inputs and every other input weight starts
at zero, so fine-tuning starts from exactly the baseline's behaviour (a unit test checks that
the Q-values are identical). It was trained with lr 1e-5 and a ×1/8 learning rate on its input
layer because it was less stable to fine-tune. The architecture (Double/Dueling) always
matches the baseline.

### Round 3 – v2 results

Mean over severities 0.25–1.0, success / landed ([`results/summary.md`](results/summary.md)):

| Fault | A: baseline | B: v1 | C: v1 + history | **D: v2** |
|---|---|---|---|---|
| Side-engine failure | 94% / 94% | 70% / 82% | 76% / 76% | 88% / 89% |
| Main-engine sputter | 35% / 35% | 26% / 29% | 26% / 26% | 32% / 32% |
| Sensor noise | 0% / 0% | 24% / 25% | 31% / 33% | 0% / 0% |
| Sensor delay | 52% / 54% | 58% / 63% | 53% / 54% | 66% / 66% |
| **No fault** | 100% / 100% | 81% / 91% | 97% / 97% | 98% / 98% |

E is not listed: its promoted model is the baseline, and it matches A in every one of the
2000 suite episodes ([below](#v2-memory-no-improvement-found--baseline)).

**Recoverable cells vs all cells.** The landed rate pooled over the cells of each
recoverability class, paired by cell and seed, against the baseline
([`results/fault_pooled_comparisons.csv`](results/fault_pooled_comparisons.csv)). p is McNemar's
exact test on the pooled pairs, unadjusted. The same seeds recur in every cell, so treat it
as a summary; the per-cell Holm-corrected tests are the primary evidence.

| Landed rate | Recoverable (7 cells) | Partial (6 cells) | Unrecoverable (3 cells) | All faulty (16 cells) |
|---|---|---|---|---|
| A: baseline | 91.1% | 14.5% | 3.0% | 45.9% |
| B: v1 | 84.4% (−6.7, p = 5e-05) | 32.5% (+18.0, p = 6e-14) | 2.7% (−0.3, p = 1) | 49.6% (+3.8, p = 0.002) |
| C: v1 + history | 77.4% (−13.7, p = 1e-16) | 29.8% (+15.3, p = 2e-10) | 11.3% (+8.3, p = 2e-04) | 47.2% (+1.3, p = 0.32) |
| **D: v2** | **89.0% (−2.1, p = 0.14)** | **20.5% (+6.0, p = 2e-04)** | 1.3% (−1.7, p = 0.06) | **46.9% (+1.0, p = 0.27)** |

Per cell (Holm-corrected), **no agent is significantly better than the baseline in any of the
7 recoverable cells**; B and C are each significantly worse in one of them (side engine 1.0),
D in none.

**What v2 fixed:**

- **Clean performance is preserved:** 98% clean success in the suite (B: 81%), 96% on the
  fresh validation seeds.
- **The validation gain is consistent across all 3 seeds.** From the baseline's 48.3% at step
  0, the selected checkpoints reached 57.5%, 55.0% and 57.1% (seeds 0, 1, 2). On the fresh
  re-check they scored 54.6%, 57.1% and 52.9%, against 47.9% for the baseline on the same seeds
  (the promoted E model, which is the baseline)
  ([`results/fault_aware_v2_validation.csv`](results/fault_aware_v2_validation.csv),
  [`results/fault_aware_v2_selection.json`](results/fault_aware_v2_selection.json)).
- **No significant loss in any suite cell**, unlike B and C, and a significant gain under the
  strongest sensor delay: 32% landed vs 5% (+27 points, p = 1.4e-05 after Holm).
- In the partial cells it lands more often than the baseline (20.5% vs 14.5%).

**What v2 did not fix:**

- **Noise robustness is lost:** 0% landed under every noise severity, like the baseline,
  while B and C learned up to 48% and 66%. This is partly a selection outcome. Seeds 1 and 2
  did learn some noise robustness (50% and 33% landed at noise 0.25 on the fresh validation
  seeds), but both reached 94% clean success there, just under the 95% bar. Seed 0, the only
  seed that passed, has 0%. On 50 clean episodes, 94% vs 96% is a single episode.
- **The suite-level gain is small:** +1.0 points over all 16 faulty cells (not significant),
  and −2.1 points on the recoverable cells (not significant).
- **Fine-tuning stayed unstable even at lr 3e-5:** clean success dipped to 62%, 64% and 46%
  during training (seeds 0, 1, 2), and only 4, 3 and 6 of the 20 checkpoints per seed were
  eligible. Robust selection kept the instability out of the promoted model, but it limited
  what could be learned.

![v2 validation during fine-tuning](results/figures/fault_aware_v2_validation.png)

### v2-memory: no improvement found (= baseline)

**E selected fine-tuning step 0 on all 3 seeds, so the promoted model
`models/fault_aware_v2_memory.pt` is the baseline itself** (widened input, identical
Q-values). None of its 60 later checkpoints (20 per seed) reached 95% clean success on
validation. Its clean success fell as low as 38%, 10% and 14% (seeds 0, 1, 2). Even ignoring
the clean bar, its best robustness scores (46.7%, 45.0%, 50.8%) barely moved from the
baseline's 48.3%. In the fault suite it matches the baseline in all 2000 episodes, with and
without the filter. It is therefore labelled *"v2-memory (no improvement found = baseline)"*
in [`results/summary.md`](results/summary.md), left out of the figures and GIFs, and not
offered as an agent on the website. In the diagnostic runs, dropping the action inputs did not
remove the instability, so the 96-input network itself is harder to fine-tune.

### What the agents do: representative episodes

<table>
<tr><th></th><th>A: baseline</th><th>B: v1</th><th>C: v1 + history</th><th>D: v2</th></tr>
<tr><td><b>No fault</b></td>
<td><img src="results/media/baseline__clean.gif" width="200" alt="Baseline without a fault"><br>lands 10/10</td>
<td>–</td><td>–</td>
<td><img src="results/media/fault_aware_v2__clean.gif" width="200" alt="v2 agent without a fault"><br>lands 10/10</td></tr>
<tr><td><b>Left thruster dies mid-flight</b></td>
<td><img src="results/media/baseline__dead_left_engine.gif" width="200" alt="Baseline with a dead left thruster"><br>lands 8/10</td>
<td><img src="results/media/fault_aware__dead_left_engine.gif" width="200" alt="v1 agent with a dead left thruster"><br>lands 5/10</td>
<td><img src="results/media/fault_aware_history__dead_left_engine.gif" width="200" alt="v1 agent with history and a dead left thruster"><br>lands 1/10</td>
<td><img src="results/media/fault_aware_v2__dead_left_engine.gif" width="200" alt="v2 agent with a dead left thruster"><br>lands 7/10</td></tr>
<tr><td><b>Sensor noise (σ = 0.25)</b></td>
<td><img src="results/media/baseline__noise.gif" width="200" alt="Baseline under sensor noise"><br>lands 0/10</td>
<td><img src="results/media/fault_aware__noise.gif" width="200" alt="v1 agent under sensor noise"><br>lands 5/10</td>
<td><img src="results/media/fault_aware_history__noise.gif" width="200" alt="v1 agent with history under sensor noise"><br>lands 3/10</td>
<td><img src="results/media/fault_aware_v2__noise.gif" width="200" alt="v2 agent under sensor noise"><br>lands 0/10</td></tr>
</table>

<sub>Each GIF is the *representative* episode of 10 showcase episodes (seeds 7000000–7000009,
fault onset at a random step in [0, 150] as in the suite): the majority outcome, then the
median return (lower median for an even count). The website's replay mode shows all 10
episodes of the same scenarios ([`evaluation/showcase.py`](src/lander/evaluation/showcase.py),
log in [`results/media/media_log.json`](results/media/media_log.json)). The heuristic's clean
GIF is [`results/media/heuristic__clean.gif`](results/media/heuristic__clean.gif) (lands 9/10).</sub>

### Sensor filter

An exponential moving average on the 6 continuous readings,
`y_t = α·x_t + (1 − α)·y_(t−1)` ([`envs/filters.py`](src/lander/envs/filters.py)), placed
between the (possibly faulty) sensors and the agent. It is not learned and works with any
agent (fault suite: `heuristic+filter`, `baseline+filter`, `fault_aware_v2+filter`; website: a
toggle in the Fault Lab). **α = 0.6** was chosen on the validation seeds
([`results/filter_tuning.md`](results/filter_tuning.md)).

**It helps the heuristic, not the DQN agents.** Under sensor noise 0.25, the heuristic goes
from 8% to **76%** landed, and from 2% to 21%
averaged over all noise severities, at the cost of some clean success (91% → 85%). The
baseline stays at 0% landed under every noise severity, and v2 goes from 0% to 2% on average.
For the networks the filter even hurts under sensor delay, because the moving average adds lag
of its own: with the filter the baseline is significantly worse at delay 0.5 (82% → 62%).

A short explanation. At α = 0.6 the filter shrinks stationary noise only to about two thirds
of its size (by a factor √(α / (2 − α))). The heuristic is a proportional controller whose
commands change smoothly with its inputs, so less noise directly means smaller errors, and
that is enough to bring it back. The DQN agents were trained on exact readings only, and the
residual noise still keeps them hovering (92% time-outs at noise 0.25 with the filter, 87%
without). Even heavy smoothing (α = 0.2) gave the baseline only 7% landed at noise 0.25 on the
validation seeds.

![Sensor filter effect](results/figures/filter_effect.png)

### Conclusions

**Robustness to different fault types conflicts, and no single agent dominates.** Best mean
landed rate over severities 0.25–1.0 per fault type, among the DQN agents
([`results/summary.md`](results/summary.md)):

| | Best agent | Landed |
|---|---|---:|
| No fault | A: baseline | 100% |
| Side-engine failure | A: baseline | 94% |
| Main-engine sputter | A: baseline | 35% |
| Sensor noise | C: v1 + history | 33% |
| Sensor delay | D: v2 | 66% |

Noise robustness (B, C) came with losses with a dead side thruster and under a strong sputter.
v2 avoided those losses but gave up the noise robustness, and gained mainly under sensor
delay. The filter rescues the heuristic under noise but makes every agent worse under delay.
In the recoverable cells the fault-free baseline is never beaten significantly. All gains
appear where faults are only partly survivable, and some faults (sputter ≥ 0.75 once active,
strong noise) cannot be survived by any controller here.

1. Double and Dueling DQN: no significant gain on LunarLander (3 seeds, p ≥ 0.30).
2. v1 fault training: a real trade-off. Significantly better under sensor noise (C also
   under the strongest delay), worse with a dead side engine and strong sputter, with clean success down
   to 81% for B. A large share (25–42%) of its faulty training episodes were unsurvivable.
3. v2 fine-tuning: kept the clean task (98%), gained on validation with all 3 seeds and never
   lost significantly in the suite. But it lost the noise robustness, and its suite-level gain
   is small (+1.0 points over all faulty cells, n.s.), significant only at sensor delay 1.0.
4. v2-memory: no improvement; the promoted model is the baseline.
5. Sensor filter: helps the heuristic under noise (8% → 76% at σ = 0.125), not the networks.

## Training Progress Videos

These clips document a **new, independent demonstration run**, not the runs used for the
experimental results above. The local files contained only promoted models from different
runs and training strategies, with no matching early/middle/final checkpoint series.
The original [`Trainer`](src/lander/training/trainer.py) and
[`DQNAgent`](src/lander/agents/dqn.py) are reused with
[`configs/ablation/dqn.yaml`](configs/ablation/dqn.yaml): the same 8-256-256-4 network,
hyperparameters, 500,000-step budget and unmodified Gymnasium reward. Only the output root
is redirected; the original default training seed **0** is retained. The isolated run,
logs and exact-step checkpoints are under `results/media/training/run/`.

**Fixed recording rule:** one complete, clean `LunarLander-v3` episode from each exact
10,000-, 250,000- and 500,000-step checkpoint, always with evaluation seed **1,000,000**
and greedy action selection (`explore=False`). This fixes the terrain and initial push;
the script also checks that the initial observations match. The final clip uses the
500,000-step snapshot, rather than choosing `best.pt`. There are no retries or episode
selection based on return or outcome. These individual episodes illustrate behavior and
are not replacements for the multi-seed experimental metrics.

| Stage / MP4 download | Training steps | Episode return | Actual outcome | Episode steps | Video duration | File size |
|---|---:|---:|---|---:|---:|---:|
| [Early](results/media/training/early.mp4) | 10,000 | -500.428 | Crashed | 80 | 10.00 s | 45,525 bytes |
| [Middle](results/media/training/middle.mp4) | 250,000 | 56.506 | Crashed | 123 | 10.00 s | 63,974 bytes |
| [Final](results/media/training/final.mp4) | 500,000 | 299.175 | Landed | 223 | 10.00 s | 79,181 bytes |

The measured outcomes above come directly from
[`training_media_log.json`](results/media/training/training_media_log.json), which includes
the training/evaluation seeds, exact returns, outcomes, checkpoint paths and hashes, initial
observations, encoding settings and final-frame hold durations. The
[`demonstration run manifest`](results/media/training/demonstration_run.json) records the
resolved configuration, dependency versions and original source hashes. No checkpoint-step
adjustments were needed, and all three MP4s are below 10 MB and pass full H.264 decode checks.

The overlay shows the stage, training steps, running return and, at episode end, the actual
return and outcome from the existing metrics wrapper. Landing and success (return at least
200) remain distinct. MP4s use H.264, `yuv420p`, 640 × 512 at 25 fps, sampling every second
frame of the 50 Hz simulation for real-time playback. The entire episode is included. Its
final frame is held for at least one second, or longer to bring a short episode to 10 seconds;
this is a labelled terminal result, not additional flight. A full time-limit episode can
slightly exceed the preferred 20 seconds because the terminal result is kept visible.

### Reproducing the training recordings

After the existing [installation steps](#installation), check rendering and the encoder,
then use a **fresh** output directory:

```bash
python scripts/record_training_progress.py --check-only
python scripts/record_training_progress.py --out-dir results/media/training_reproduced
```

The independent [`record_training_progress.py`](scripts/record_training_progress.py)
adds checkpoint snapshots at the existing evaluation boundaries; it does not change the
trainer's operations or settings. It refuses an existing output directory by default.
For an interrupted run created by this script, use `--resume` with that same output path;
`--record-only` records saved checkpoints without training. Completed videos are never
overwritten.

### GitHub inline video upload: manual step

Repository-relative MP4 links provide downloads; they do not create GitHub's attachment
video players. **Upload all three files, `early.mp4`, `middle.mp4` and `final.mp4`, manually.**
In the README editor on **github.com**, drag each file from `results/media/training/` into
its corresponding slot below. Wait for GitHub to insert the uploaded attachment URL and
leave that URL on its own line under the stage label, replacing the comment. Keep the
download links and measured results. No GitHub attachment URLs have been invented, and
no remote README edit, commit or push has been made here.

**Early training — 10,000 steps**

<!-- Drag results/media/training/early.mp4 here in the github.com README editor. -->

**Middle training — 250,000 steps**

<!-- Drag results/media/training/middle.mp4 here in the github.com README editor. -->

**Final training — 500,000 steps**

<!-- Drag results/media/training/final.mp4 here in the github.com README editor. -->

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
  while the AI is flying, switch the sensor filter on or off, and compare agents (separate
  statistics with and without the filter). The agents offered are the heuristic, A, B, C and
  D. E is left out because its promoted model is the baseline: a second entry would fly
  exactly like A and suggest a difference that does not exist.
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
├── configs/                  # YAML configs: base, quick, ablation/*, faults/* (v1, v2,
│                             #   suite; faults/finetune_stability.md: v2 diagnostics)
├── src/lander/
│   ├── config.py             # dataclass configs, YAML `extends`, CLI overrides
│   ├── envs/                 # make_env, metrics, fault wrappers, observation (+ action)
│                             #   history, sensor filter
│   ├── agents/               # networks, replay buffer, schedules, DQN agent, baselines
│   ├── training/             # trainer (resumable, tqdm), parallel runner, fine-tuning
│                             #   init, validation set and robust selection
│   ├── evaluation/           # evaluation, aggregation and CIs, fault suite, significance
│                             #   tests and recoverability, showcase scenarios, figures, report
│   ├── export/               # weights → JSON, replays → JSON (for the website)
│   └── utils/                # seeding, logging, plotting, video, strict JSON
├── scripts/                  # command-line entry points (all support --help)
├── tests/                    # pytest, plus tests/web_parity/ (Node vs Python)
├── models/                   # selected checkpoints (baseline, fault_aware*, fault_aware_v2*;
│                             #   fault_aware_v2_memory.pt = the baseline, widened, see above)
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

# 7. Figures, tables, results/summary.md and the fault analysis
#    (results/fault_analysis.md: significance tests, pooled comparisons by recoverability
#    class, severity caps, physics checks; results/ablation_tests.md)
python scripts/make_plots.py

# 8. Sensor-filter tuning on the validation seeds -> results/filter_tuning.md (a few minutes)
python scripts/tune_filter.py

# 9. Round 3: v2 agents D and E, 3 seeds each (400k fine-tuning steps from models/baseline.pt);
#    writes models/fault_aware_v2*.pt and results/fault_aware_v2_selection.json
#    (make_plots.py then summarises the validation logs in results/fault_aware_v2_validation.csv)
python scripts/train_fault_aware_v2.py --workers 6
#    optional: Double-DQN versions for comparison (fault_aware_v2_double, ...)
python scripts/train_fault_aware_v2.py --workers 6 --double

# 10. Suite again (adds v2 and the +filter agents; cached cells are reused), figures
python scripts/run_fault_suite.py --workers 4
python scripts/make_plots.py

# 11. GIFs, website export and JS parity report
python scripts/record_media.py
python scripts/export_web.py
python tests/web_parity/compare_agents.py
```

The severity caps and validation cells in
[`configs/faults/fault_aware_v2.yaml`](configs/faults/fault_aware_v2.yaml) come from step 7's
`results/fault_analysis.md`; check them if you rerun everything from scratch. The v2
learning rates come from short diagnostic runs, reproducible with
`python scripts/diagnose_finetune.py --workers 5` (about 10 minutes, writes to `runs/diag_v2/`
and regenerates [`configs/faults/finetune_stability.md`](configs/faults/finetune_stability.md)).

**Runtimes.** These are estimates from short runs on a laptop CPU (Intel i7-1355U, about 450
environment steps per second per process with one torch thread). A 500k-step run takes
roughly 20–30 minutes on its own. Parallel processes are each somewhat slower, so the
12-run ablation takes about 1.5–2.5 hours with 4 workers, and the six 1M-step fault-aware runs
about 2–3 hours. The fault suite (every agent × 20 cells × 100 episodes) takes tens of
minutes. A v2 run (400k steps plus 21 validations of 290 episodes) takes roughly 10–15
minutes on its own; the six v2 runs take about 30–45 minutes with 6 workers.
A GPU is not needed: the networks are small, and `device: auto` can be set if one is
available.

**Less time?** Add `--quick` to `run_ablation.py` / `train_fault_aware.py` /
`train_fault_aware_v2.py` (200k / 400k / 200k steps, from [`configs/quick.yaml`](configs/quick.yaml),
[`configs/faults/quick.yaml`](configs/faults/quick.yaml) and
[`configs/faults/quick_v2.yaml`](configs/faults/quick_v2.yaml)). Results will be weaker.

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
The v2 tests ([`tests/test_v2.py`](tests/test_v2.py)) cover the observation-and-action
history layout, the EMA filter and wrapper order, severity caps and the curriculum, agent
specs with `+filter`, fine-tuning initialisation (a widened network reproduces the
baseline's Q-values exactly), per-layer learning rates, the validation set and selection
rule, a robust fine-tuning smoke run, McNemar/Holm and the recoverability caps, and the
representative-episode rule. A JS parity test replays a Python episode of a memory agent
behind the filter under sensor noise and checks that the JS inputs, Q-values and actions match.
The analysis tests ([`tests/test_final.py`](tests/test_final.py)) cover the pooled comparisons
by recoverability class, the late-onset and outcome tables, the share of training episodes
above the caps, the exact permutation test, the validation-log summary, and the handling of
agents whose promoted model is the baseline (labelled in the summary, left out of figures,
GIFs and the website export).

## Limitations and future work

**Limitations.**

- **Few seeds:** 3 seeds per variant. The ablation cannot show a significant difference
  between variants at this budget (smallest attainable p = 0.1), and v2's seed choice hinged
  on a 1-episode difference in clean success (94% vs 96% of 50 validation episodes).
- **Caps come from the test suite:** the v2 severity caps and validation cells were chosen
  from round-2 fault-suite results. The validation *seeds* are disjoint from the suite, but
  the choice of which severities count as survivable used suite data, a mild form of test-set
  reuse. The classes also depend on which agents are in the suite: two cells moved from
  unrecoverable to partial once the v2 and `+filter` agents were added.
- **The pooled p-values are summaries:** the same seeds recur in every cell, so pooled pairs
  are not fully independent; the per-cell Holm-corrected tests are the primary evidence.
- **Fine-tuning instability:** even at lr 3e-5, v2's clean success dipped as low as 46%
  during training, and the memory network never produced an eligible checkpoint. Robust
  selection protects the promoted model but cannot recover what training lost.
- **Discrete actions:** sputter is modelled as random misfires because the action space is
  discrete; the continuous `LunarLander` variant would allow partial thrust loss.
- **No fault signal:** agents are never told that a fault is active.
- **Sim-to-sim gap in the browser:** float32 Box2D vs float64 planck.js makes long JS
  trajectories differ slightly from Python; replay mode shows the exact Python episodes.

**Future work.**

- **A fault detector that switches between specialist policies.** The agents' strengths are
  complementary: C under noise, D under delay, A with a dead side engine and without faults. A
  classifier on the recent observation-action history could recognise the active fault and
  hand control to the matching specialist, instead of asking one network to cover conflicting
  fault types.
- **Higher learning rates with stability tricks**, so that fine-tuning can move further from
  the baseline without losing the clean task: a penalty that keeps the weights or Q-values
  close to the baseline's (L2-SP, EWC, distillation), a replay buffer pre-filled with clean
  baseline flights, learning-rate warm-up, or freezing the lower layers.
- **Recurrent networks** (e.g. a GRU, as in DRQN) instead of a fixed observation window, so
  that the agent can integrate evidence of a fault over a longer horizon.
- **A noise-aware estimator:** a Kalman filter on the known lander dynamics instead of a fixed
  moving average, or training on filtered observations so that the networks see what they
  will get.
- **More seeds and larger validation sets**, so that selection decisions do not hinge on single
  episodes; plus prioritized replay, n-step returns and distributional RL.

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
