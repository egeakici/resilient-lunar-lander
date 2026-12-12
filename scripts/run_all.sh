#!/usr/bin/env bash
# Run the whole pipeline, sequentially, from the repository root (Linux/macOS/Git Bash).
#
#   bash scripts/run_all.sh              # full budget (see README for runtimes)
#   QUICK=1 bash scripts/run_all.sh      # reduced-step profile (configs/quick.yaml)
#   WORKERS=4 bash scripts/run_all.sh    # parallel training/evaluation processes
#
# Every step is resumable: finished training runs and cached fault-suite cells are skipped,
# so the script can simply be restarted after an interruption.
set -euo pipefail

cd "$(dirname "$0")/.."

WORKERS="${WORKERS:-4}"
QUICK_FLAG=""
if [[ "${QUICK:-0}" == "1" ]]; then
  QUICK_FLAG="--quick"
fi

PY="${PYTHON:-python}"

step() { printf '\n==> %s\n' "$*"; }

step "1/9 Check the environment"
"$PY" scripts/check_env.py

step "2/9 Baselines: random and heuristic, 100 episodes each"
"$PY" scripts/evaluate.py --agent random --agent heuristic --episodes 100 \
  --out results/baselines.csv --summary-out results/baselines.md

step "3/9 Round 1: ablation (4 variants x 3 seeds)"
"$PY" scripts/run_ablation.py --workers "$WORKERS" $QUICK_FLAG

step "4/9 Select the baseline variant -> models/baseline.pt"
"$PY" scripts/select_baseline.py

step "5/9 Round 2: fault-aware training (2 agents x 3 seeds)"
"$PY" scripts/train_fault_aware.py --workers "$WORKERS" $QUICK_FLAG

step "6/9 Robustness suite (all agents x fault types x severities)"
"$PY" scripts/run_fault_suite.py --workers "$WORKERS"

step "7/9 Figures, tables and results/summary.md"
"$PY" scripts/make_plots.py

step "8/9 GIFs for the README"
"$PY" scripts/record_media.py

step "9/9 Export to the website and check JS parity"
"$PY" scripts/export_web.py
if command -v node >/dev/null 2>&1; then
  "$PY" tests/web_parity/compare_agents.py
else
  echo "Node.js not found: skipping the JS parity check (live mode keeps its default label)."
fi

printf '\nDone. Open results/summary.md, or serve docs/ with: python -m http.server -d docs\n'
