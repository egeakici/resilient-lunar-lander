# Project Brief: `resilient-lunar-lander`

> **Houston, We Have a Problem: Fault-Tolerant Lunar Landing with DQN from Scratch**

You are building a complete reinforcement learning project for an *Introduction to Artificial Intelligence* university course. Read this entire brief before writing any code. Follow it phase by phase.

---

## 0. Ground rules (read first, follow always)

1. **Language:** Everything is in English: code, comments, docstrings, configs, logs, README, website text, commit messages.
2. **Implement the RL algorithms from scratch** with PyTorch. Do **not** use Stable-Baselines3, RLlib, CleanRL imports, Tianshou or any other RL library. Gymnasium is used only for the environment.
3. **Modular code.** Small focused modules, clear interfaces, no 600-line scripts. Type hints and docstrings on public functions and classes. Configuration lives in YAML files, not hard-coded constants.
4. **Git:** The user makes all commits and pushes personally. **Never run `git add`, `git commit`, `git push`, `git rebase`, `git reset` or any other command that changes git history or the index.** Read-only commands such as `git status` and `git diff` are fine. If the folder is not a git repo, do not run `git init`; tell the user.
5. **Work phase by phase** (Section 6). At the end of every phase:
   - run the tests and smoke checks for that phase and show that they pass,
   - give a short summary of what was built and list the files created or changed,
   - propose **one or more commit messages** in Conventional Commits format (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `refactor:`), and say which files belong in each commit if you propose more than one,
   - **STOP and wait** for the user to say "continue". Do not start the next phase on your own.
6. **Long training runs:** Do not block the session for hours. Run short smoke tests yourself (a few thousand steps). For full training, give the user the exact commands (and the run-all script) and wait for them to report that the runs finished.
7. **Never invent results.** Every number, table and plot in the README and on the website must come from files actually produced by the scripts. If results do not exist yet, leave a clearly marked placeholder.
8. **Dependencies:** Use the list in Section 2. Ask before adding anything else.
9. **Port from source, not from memory.** When you need details of `LunarLander` (constants, physics, reward, observation normalization, termination), open the installed source file (`gymnasium/envs/box2d/lunar_lander.py` in the active virtual environment) and read it.

---

## 1. Project story and goals

The agent learns to land a spacecraft in Gymnasium's `LunarLander-v3` (discrete actions). The project then asks: **what happens when something breaks mid-flight, such as an engine failure or faulty sensors, and can we train an agent that keeps landing anyway?**

Deliverables:

1. **DQN from scratch**, plus Double DQN and Dueling DQN as switchable options, with an ablation study over several seeds.
2. **Fault injection** as Gymnasium wrappers: side-engine failure, sputtering main engine, sensor noise, sensor delay, with a configurable onset time and severity.
3. **Robustness evaluation:** how a normally trained agent degrades under each fault type and severity.
4. **Fault-aware training:** agents trained with randomized faults, compared with the baseline agent on the same fault suite. One variant also gets a short observation history (frame stacking), so it can detect faults from the dynamics.
5. **Interactive website** on GitHub Pages (from the `docs/` folder): play the game with the keyboard, watch the AI land, play Human vs AI side by side, and break the AI's engines live in a "Fault Lab".
6. **Polished README** with results, GIFs, reproduction commands and a link to the live site.

---

## 2. Tech stack

- **Python 3.11** (3.10–3.12 is acceptable; avoid 3.13 because Box2D wheels can be missing).
- `gymnasium[box2d]` (≥ 1.0, uses `LunarLander-v3`), `torch`, `numpy`, `pyyaml`, `pandas`, `matplotlib`, `imageio` (+ `imageio-ffmpeg` if needed for MP4), `tqdm`, `pytest`, `ruff`.
- **Box2D installation notes:** `box2d-py` builds with SWIG. Install `swig` first (`pip install swig`) and then `pip install "gymnasium[box2d]"`. On **Windows**, if the build still fails, the user may need "Microsoft C++ Build Tools". On **macOS**, `brew install swig` is an alternative. Detect the user's OS, put the right steps in the README, and verify the install by creating the environment and running one episode.
- **Device:** default to CPU (small MLPs often train faster on CPU). Support `cuda` and `mps` through a config option (`device: auto|cpu|cuda|mps`).
- **Website:** plain HTML, CSS and JavaScript (ES modules), **no build step and no framework**. Physics with **planck.js** (a JavaScript port of Box2D). Vendor a pinned copy into `docs/vendor/` so the site does not depend on a CDN. Node.js is used only for the physics parity test (Phase 7).

---

## 3. Repository structure

Use this structure. Small adjustments are fine if you explain them.

```
resilient-lunar-lander/
├── README.md
├── LICENSE                      # MIT
├── pyproject.toml               # package metadata, ruff config; the package is installable with `pip install -e .`
├── requirements.txt
├── .gitignore                   # .venv, __pycache__, runs/, *.egg-info, .DS_Store, node_modules/, etc.
├── configs/
│   ├── base.yaml                # shared defaults
│   ├── ablation/                # dqn.yaml, double.yaml, dueling.yaml, double_dueling.yaml
│   ├── faults/                  # fault suite definition + fault-aware training configs
│   └── quick.yaml               # reduced-step profile for limited time
├── src/lander/
│   ├── __init__.py
│   ├── config.py                # dataclass configs, YAML loading, merging, CLI overrides
│   ├── envs/
│   │   ├── factory.py           # make_env(cfg): base env + wrappers in the right order
│   │   ├── faults.py            # fault wrappers (Section 5)
│   │   ├── history.py           # observation frame-stacking wrapper
│   │   └── metrics.py           # wrapper that tracks landing/crash outcome and fuel use
│   ├── agents/
│   │   ├── networks.py          # MLP Q-network and Dueling Q-network
│   │   ├── replay_buffer.py     # NumPy ring buffer
│   │   ├── dqn.py               # DQNAgent: act, learn, target update, save/load
│   │   ├── schedules.py         # epsilon schedules
│   │   └── baselines.py         # RandomAgent, HeuristicAgent (wraps Gymnasium's heuristic)
│   ├── training/
│   │   └── trainer.py           # training loop, periodic evaluation, checkpointing, logging
│   ├── evaluation/
│   │   ├── evaluate.py          # evaluate an agent for N episodes with fixed seeds
│   │   ├── fault_suite.py       # agents × fault types × severities
│   │   └── aggregate.py         # combine seeds, compute mean/std/CI
│   ├── export/
│   │   ├── weights.py           # network → JSON for the browser
│   │   └── replays.py           # record episodes → JSON for the browser replay mode
│   └── utils/
│       ├── seeding.py
│       ├── logging.py           # CSV logger (+ optional TensorBoard)
│       ├── plotting.py          # consistent plot style
│       └── video.py             # GIF/MP4 recording
├── scripts/
│   ├── train.py                 # python scripts/train.py --config configs/ablation/dqn.yaml --seed 0
│   ├── evaluate.py
│   ├── run_ablation.py          # all variants × seeds (can run several processes in parallel)
│   ├── run_fault_suite.py
│   ├── train_fault_aware.py     # or reuse train.py with a config, whichever is cleaner
│   ├── make_plots.py            # regenerates every figure in results/ from saved logs
│   ├── record_media.py          # GIFs for README
│   ├── export_web.py            # weights + replays + plots → docs/
│   ├── run_all.sh               # the whole pipeline, sequentially (Linux/macOS)
│   └── run_all.ps1              # the same for Windows PowerShell
├── tests/                       # pytest
├── models/                      # final selected checkpoints (small .pt files, committed)
├── results/                     # aggregated CSV/Markdown tables, plots, GIFs (committed)
├── runs/                        # raw per-run logs and checkpoints (gitignored)
└── docs/                        # GitHub Pages website (Section 7)
```

Each training run writes to `runs/<experiment>/<variant>/seed_<n>/` and saves: a copy of the resolved config, `metrics.csv` (per-episode training returns), `eval.csv` (periodic evaluations), `best.pt`, `last.pt`.

---

## 4. RL algorithm specification

### 4.1 Q-networks
- `QNetwork`: MLP `obs_dim → 256 → 256 → n_actions`, ReLU. Hidden sizes are configurable.
- `DuelingQNetwork`: shared trunk → value stream `V(s)` and advantage stream `A(s,a)`, combined as `Q = V + A − mean(A)`.

### 4.2 Replay buffer
- Pre-allocated NumPy arrays (obs, action, reward, next_obs, terminated), ring buffer, uniform sampling, returns torch tensors on the target device.

### 4.3 DQN agent
- Epsilon-greedy action selection, epsilon decays linearly from `1.0` to `eps_final` over `exploration_fraction × total_steps`.
- Loss: Huber (smooth L1). Optimizer: Adam. Gradient-norm clipping (configurable, default 10).
- Target network with hard updates every `target_update_interval` steps (also support soft updates with `tau` as an option).
- **Double DQN** (`double: true`): the online network selects `argmax a'`, the target network evaluates it.
- **Dueling** (`dueling: true`): use `DuelingQNetwork`.
- **Correct bootstrapping:** use Gymnasium's `terminated` and `truncated` correctly. Bootstrap through `truncated` (time limit), do **not** bootstrap through `terminated`. Store only `terminated` as the "done" flag in the buffer. Add a unit test for this.
- `save()`/`load()` store network weights, the config and metadata (variant, obs_dim, obs_stack, training steps).

### 4.4 Starting hyperparameters (put them in `configs/base.yaml`)
These are known to work for LunarLander. Tune them only if the baseline fails to reach the target.

| Parameter | Value |
|---|---|
| total_steps | 500,000 (`quick.yaml`: 200,000) |
| learning_rate | 6.3e-4 |
| gamma | 0.99 |
| buffer_size | 100,000 |
| batch_size | 128 |
| learning_starts | 10,000 |
| train_freq | 4 (one gradient step every 4 env steps) |
| target_update_interval | 1,000 steps |
| exploration_fraction | 0.12 |
| eps_final | 0.05 |
| hidden_sizes | [256, 256] |
| eval_every | 10,000 steps, 10 greedy episodes on separate eval seeds |

### 4.5 Training loop
- Periodic greedy evaluation on a separate eval environment with fixed seeds. Save `best.pt` by mean eval return.
- Log per-episode return, length, epsilon, loss and steps/sec. Show a tqdm progress bar.
- Full seeding (Python, NumPy, torch, env reset seeds, action space) for reproducibility.

### 4.6 Success definition
- **Solved:** mean return ≥ 200 over **100** greedy evaluation episodes.
- Per-episode outcome flags, computed in `envs/metrics.py`. Verify the logic against the source; the intent is:
  - `crashed`: the episode ended through `game_over` (body contact) or by leaving the viewport (`abs(x) ≥ 1`),
  - `landed`: the episode terminated because the lander came to rest (not awake) without crashing,
  - `success`: episode return ≥ 200,
  - also record `main_engine_frames` and `side_engine_frames` as a fuel-use metric.

---

## 5. Fault injection specification

Implement each fault as a Gymnasium wrapper in `src/lander/envs/faults.py`. Common behaviour:

- **Onset:** the fault activates at a step sampled uniformly from `[onset_min, onset_max]` (default `[0, 150]`), so failures happen mid-flight. `onset_min = onset_max = 0` means "broken from the start".
- **Severity:** each fault has a scalar severity in `[0, 1]`, mapped to a concrete parameter (below).
- **Info dict:** add `fault_type`, `fault_active` and `fault_severity` to `info` at each step for logging.
- Faults never change the reward function, and they never tell the agent directly that a fault is active (the observation stays 8-dimensional, unless the history wrapper is used).

| Wrapper | Kind | Behaviour | Severity mapping |
|---|---|---|---|
| `SideEngineFailure(side="left"/"right"/"random")` | action | When active, the chosen side engine's action becomes no-op (0). | Probability that the engine fails to fire on a given step (1.0 = completely dead). |
| `MainEngineSputter` | action | When active, the main-engine action (2) fires only with probability `1 − p`, otherwise no-op. This models partial power loss within the discrete action space. | `p` = severity × 0.8 (cap so the main engine never fully dies; a lander without a main engine cannot land). |
| `SensorNoise` | observation | Adds Gaussian noise to the 6 continuous observation dimensions (not the leg-contact flags). | `sigma` = severity × `max_sigma` (default `max_sigma = 0.5`, relative to the observation scale; document the choice). |
| `SensorDelay` | observation | The agent receives the observation from `k` steps ago (FIFO buffer, padded with the first observation). | `k` = round(severity × `max_delay`) (default `max_delay = 10`). |
| `RandomFaults` | composite | **For training.** At each reset, sample a fault type (including "none" with probability `p_none`, default 0.3) and a severity uniformly from a range, then delegate to that fault. | Configurable distribution. |

`envs/history.py`: an `ObservationHistory(k)` wrapper that concatenates the last `k` observations (default `k = 4`), so `obs_dim` becomes `8k`.

**Check which side is which.** Action 1 is "fire left orientation engine", action 3 is "fire right orientation engine". Add a test or a short script that confirms the direction of the resulting rotation/translation and name things consistently (the website keyboard mapping depends on it).

### 5.1 Fault suite (Phase 4)
- Agents: random, heuristic, best baseline DQN variant (from the ablation), and later the fault-aware agents.
- Grid: each fault type × severities `[0.0, 0.25, 0.5, 0.75, 1.0]`, onset sampled from `[0, 150]`, **100 episodes** per cell with a fixed list of seeds (every agent sees exactly the same scenarios).
- Save a long-format CSV `results/fault_suite.csv` (agent, fault, severity, seed, episode, return, success, landed, crashed, fuel metrics) and a Markdown summary table.

### 5.2 Fault-aware training (Phase 5)
Use the best ablation variant as the base. Train with `RandomFaults`:
- **A. `baseline`**: trained without faults (from Phase 3).
- **B. `fault_aware`**: trained with `RandomFaults`, 8-dim observation.
- **C. `fault_aware_history`**: trained with `RandomFaults` + `ObservationHistory(4)`.

B and C may need more steps (start with 1,000,000; `quick.yaml` 400,000). Use 3 seeds each. Evaluate all three on the same fault suite and compare. Also report clean (no-fault) performance, because robustness may cost some clean-task performance. That trade-off is a result worth discussing.

---

## 6. Phases

Each phase ends with: tests passing → summary → proposed commit message(s) → **STOP**.

### Phase 0: Scaffold
- Create the structure, `pyproject.toml`, `requirements.txt`, `.gitignore`, MIT `LICENSE`, and a README skeleton with the title.
- Config system (dataclasses + YAML + `--set key=value` CLI overrides), seeding and logging utilities.
- Install instructions per OS. Verify that `LunarLander-v3` runs.
- Tests: config loading and merging, seeding determinism.

### Phase 1: Environment and baselines
- `make_env` factory, `RandomAgent`, `HeuristicAgent` (using `gymnasium.envs.box2d.lunar_lander.heuristic`), outcome-metrics wrapper.
- `scripts/evaluate.py` evaluates any agent for N episodes and writes CSV.
- Evaluate random and heuristic for 100 episodes each. Record one heuristic GIF.
- Tests: env factory, metrics wrapper.

### Phase 2: DQN from scratch
- Networks, replay buffer, schedules, agent, trainer, `scripts/train.py`.
- Smoke test: 5,000 steps run end to end and produce logs and checkpoints.
- Give the user the full training command. **Acceptance: the user's full run reaches ≥ 200 mean over 100 eval episodes.** If it does not, diagnose and tune before moving on.
- Tests: buffer wraparound and sampling shapes, network output shapes, the dueling aggregation, terminated vs truncated targets, epsilon schedule, save/load roundtrip.

### Phase 3: Double DQN, Dueling DQN, ablation
- Variants: `dqn`, `double`, `dueling`, `double_dueling`, each with **3 seeds**.
- `scripts/run_ablation.py` with an option for parallel processes (`--workers N`).
- `scripts/make_plots.py`: learning curves (mean ± std shaded across seeds, smoothed eval return vs env steps, a dashed line at 200), and a final-performance bar chart. Table: final mean ± std, steps to reach 200, wall-clock time.
- Select the best variant (by final 100-episode eval mean across seeds, with steps-to-solve as a tie-breaker), copy its best checkpoint to `models/baseline.pt`, and record the choice in `results/`.

### Phase 4: Fault wrappers and robustness suite
- All wrappers from Section 5 with tests (side failure blocks the right action, sputter rate is statistically close to `p`, noise leaves leg flags untouched, delay returns the right past observation, onset timing works, info keys present).
- `scripts/run_fault_suite.py` for random, heuristic and `models/baseline.pt`.
- Plots: one degradation plot per fault type (success rate vs severity, one line per agent, with confidence intervals) and a heatmap (fault type × severity → success rate).
- Record GIFs: the baseline agent coping (or failing) with a dead left engine and with heavy sensor noise.

### Phase 5: Fault-aware training
- Configs and training for agents B and C (3 seeds each). Copy the best checkpoints to `models/fault_aware.pt` and `models/fault_aware_history.pt`.
- Re-run the fault suite with all agents. Comparison plots: degradation curves A vs B vs C, "robustness gain" chart, clean-performance comparison.
- Write `results/summary.md`: the key findings in plain language, backed by numbers from the CSVs.

### Phase 6: Export for the web
- `export/weights.py`: each model → `docs/models/<name>.json` with `{"arch": "mlp"|"dueling", "obs_dim", "obs_stack", "hidden_sizes", "layers": [...weights and biases...]}`. Round to 5 significant digits to keep the files small. Add a test that the JSON forward pass in Python (NumPy) matches the PyTorch output.
- `export/replays.py`: record about 10 episodes per scenario (clean, dead left engine, sputter, noise) as JSON containing the terrain, per-step lander position/angle/leg positions/engine flags, and the final outcome. Keep files small (for example, store every 2nd frame, rounded floats).
- Copy the selected plots into `docs/assets/`.

### Phase 7: Website (see Section 7)
- Port the environment to JavaScript, build all sections, and run the parity test.

### Phase 8: Final polish
- README (Section 8), `run_all.sh` / `run_all.ps1`, final `ruff check`, full `pytest` run, GitHub Pages instructions, and a check that every link and image path works.

---

## 7. Website specification (`docs/`)

Single-page site with a sticky navigation bar and anchors. Space theme (dark background, subtle stars), clean typography, responsive, keyboard-accessible, and readable contrast. No frameworks and no build step. Files:

```
docs/
├── index.html
├── css/style.css
├── js/
│   ├── env/lunarLander.js   # faithful port of the Gymnasium env on planck.js
│   ├── env/faults.js        # the same fault logic as the Python wrappers
│   ├── env/rng.js           # seeded PRNG (e.g. mulberry32) for reproducible scenarios
│   ├── agent/qnet.js        # loads the JSON weights, forward pass, greedy action
│   ├── render/renderer.js   # canvas renderer: terrain, helipad flags, lander, legs, flames, particles
│   ├── ui/                  # one module per section
│   └── main.js
├── models/                  # exported JSON weights
├── replays/                 # exported replay JSON
├── assets/                  # plots, GIFs, favicon
└── vendor/planck.min.js
```

### 7.1 JavaScript environment port
- Port `lunar_lander.py` faithfully: the same constants (`FPS`, `SCALE`, `MAIN_ENGINE_POWER`, `SIDE_ENGINE_POWER`, `LEG_DOWN`, viewport size, lander polygon, leg joints, engine impulse positions and dispersion), terrain generation (with the flat helipad), the random initial force, **identical observation normalization**, the identical reward (shaping difference + engine costs + ±100 terminal) and identical termination. Read the Python source when porting.
- Seeded scenarios: a scenario is defined by a seed → terrain + initial force, so the human and the AI can face exactly the same landing.
- **Parity test** (`tests/web_parity/` with a small Node script plus a Python script): Python exports a few scenarios (terrain heights, initial force) and a fixed action sequence with the resulting observations. The JS environment, driven by the same scenario and actions in Node, must match within a reasonable tolerance for the first ~100 steps. Then run each exported agent for 100 episodes in the JS environment under Node and report the success rate next to the Python result. **If the live agent performs clearly worse in JS, report it to the user** and make the replay mode the primary "Watch the AI" experience, with live mode labelled "experimental".

### 7.2 Sections
1. **Hero:** title "Houston, We Have a Problem", one-line pitch, an animated background lander (AI replay), and buttons "Play" / "Watch the AI" / "GitHub".
2. **Play:** the human controls the lander. Keyboard: `↑`/`W` main engine, `←`/`A` and `→`/`D` side engines (map them so the key matches the intuitive direction, as verified in Phase 4), `R` restart, `Space` pause. On-screen touch buttons for mobile. HUD: score, velocities, angle, leg contacts, fuel used. A clear win/crash message with the final score.
3. **Watch the AI:** select an agent (baseline / fault-aware / fault-aware + history) and a mode (live / replay). Show a live **Q-value bar chart** for the 4 actions and highlight the chosen action. This explains what the network is "thinking".
4. **Human vs AI:** two canvases side by side running **the same seeded scenario at the same time**. The human plays on the left, the AI flies on the right. At the end, compare scores, landing outcome and fuel used. Keep a small local scoreboard (wins/losses) in `localStorage`, wrapped in try/catch so the page still works when storage is unavailable.
5. **Fault Lab:** the AI flies. Toggle buttons: "Kill left engine", "Kill right engine", "Main engine sputter", and sliders for sensor noise and sensor delay. They apply immediately mid-flight. An agent selector to compare baseline vs fault-aware under the same faults, and running stats (landings / crashes / attempts) per agent in this session.
6. **Results:** the key plots from `docs/assets/` with 1–2 sentence captions each, and the main findings from `results/summary.md`.
7. **How it works:** a short, friendly explanation of the environment (state, actions, reward), DQN (Q-values, replay buffer, target network, epsilon-greedy), Double and Dueling DQN, and the fault experiments. Use a simple inline SVG diagram for the DQN loop.
8. **Footer:** course name and student name placeholders (`[Course Name]`, `[Your Name]`), GitHub repository link, license.

Performance: run the physics at 50 FPS with fixed timesteps, independent of the display refresh rate. Pause the animation of sections that are off-screen.

---

## 8. README specification

- Title: **Houston, We Have a Problem 🚀**, subtitle *Fault-Tolerant Lunar Landing with DQN from Scratch*.
- Badges (Python, PyTorch, Gymnasium, license, "Live Demo").
- Hero GIF (trained agent landing) + a prominent **Live Demo** link (`https://<username>.github.io/resilient-lunar-lander/`, placeholder username).
- Sections: Overview and motivation → Environment → Method (DQN, Double, Dueling; diagram or short equations) → Fault injection → Experiments and results (tables + plots from `results/`, findings from `summary.md`) → Interactive demo → Repository structure → Installation (per OS, including the SWIG/Box2D notes) → Reproducing the results (exact commands, expected runtimes, `quick.yaml` option) → Tests → Limitations and future work → References → License and acknowledgements.
- References: Mnih et al. 2015 (DQN, *Nature*), van Hasselt et al. 2016 (Double DQN), Wang et al. 2016 (Dueling DQN), Gymnasium documentation (LunarLander), planck.js.
- **Deploying the site:** GitHub → Settings → Pages → Source: "Deploy from a branch" → `main` / `/docs`.

---

## 9. Quality checklist (verify before saying a phase is done)

- `pytest` passes, `ruff check .` is clean.
- Scripts run from the repository root and have `--help`.
- No absolute paths or machine-specific values in the code or configs.
- Plots have titles, axis labels with units, legends and a consistent style, and are saved as PNG (150 dpi or more).
- Raw runs stay in `runs/` (gitignored). Only final models, aggregated results and media are committed.
- Every claim in the README and on the website is backed by a file in `results/`.

---

**Start now with Phase 0.** Before writing code, briefly confirm your understanding of the plan, state the OS you detect, and list any questions. Then proceed.
