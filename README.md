# Houston, We Have a Problem 🚀

*Fault-Tolerant Lunar Landing with DQN from Scratch*

> 🚧 **Work in progress.** This README is a skeleton. Results, figures and the live demo
> link will be added once the experiments have been run. No results are reported yet.

**Live Demo:** _coming soon_ (`https://<username>.github.io/resilient-lunar-lander/`)

## Overview

An agent learns to land a spacecraft in Gymnasium's `LunarLander-v3` with a Deep Q-Network
implemented from scratch in PyTorch (plus Double DQN and Dueling DQN). The project then
asks: **what happens when an engine fails or the sensors break mid-flight, and can we train
an agent that keeps landing anyway?**

_Sections to come: Environment · Method · Fault injection · Experiments and results ·
Interactive demo · Repository structure · Reproducing the results · Tests · Limitations ·
References._

## Installation

Requires **Python 3.10–3.12** (3.11 recommended). Avoid Python 3.13: Box2D wheels may be
missing for it. `box2d-py` is built with **SWIG**, so SWIG must be installed *before*
`gymnasium[box2d]`.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install swig
pip install -r requirements.txt
pip install -e .
```

If building `box2d-py` fails with a compiler error, install the
[Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
("Desktop development with C++" workload) and run `pip install -r requirements.txt` again.
If script activation is blocked, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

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
pytest                        # unit tests
```

## Configuration

Experiments are configured with YAML files in [`configs/`](configs/). A config can
`extends` another one and states only what differs (for example
[`configs/ablation/dueling.yaml`](configs/ablation/dueling.yaml) extends
[`configs/base.yaml`](configs/base.yaml)). Several `--config` files are merged in order, and
any value can be overridden on the command line:

```bash
python scripts/train.py --config configs/ablation/dqn.yaml --config configs/quick.yaml \
    --seed 0 --set agent.learning_rate=1e-3
```

Each run writes to `runs/<experiment>/<variant>/seed_<n>/`.

## License

[MIT](LICENSE)
