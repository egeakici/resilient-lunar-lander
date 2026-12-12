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

step "1/13 Check the environment"
"$PY" scripts/check_env.py

step "2/13 Baselines: random and heuristic, 100 episodes each"
"$PY" scripts/evaluate.py --agent random --agent heuristic --episodes 100   --out results/baselines.csv --summary-out results/baselines.md

step "3/13 Round 1: ablation (4 variants x 3 seeds)"
"$PY" scripts/run_ablation.py --workers "$WORKERS" $QUICK_FLAG

step "4/13 Select the baseline variant -> models/baseline.pt"
"$PY" scripts/select_baseline.py

step "5/13 Round 2: fault-aware v1 training (2 agents x 3 seeds)"
"$PY" scripts/train_fault_aware.py --workers "$WORKERS" $QUICK_FLAG

step "6/13 Robustness suite (baseline, v1, references)"
"$PY" scripts/run_fault_suite.py --workers "$WORKERS"

# The diagnosis (results/fault_analysis.md) gives the severity caps and validation cells that
# configs/faults/fault_aware_v2.yaml uses; check them if the numbers change.
step "7/13 Figures, fault analysis and results/summary.md"
"$PY" scripts/make_plots.py

step "8/13 Sensor-filter tuning on the validation seeds"
"$PY" scripts/tune_filter.py

step "9/13 Round 3: fault-aware v2 fine-tuning (2 agents x 3 seeds)"
"$PY" scripts/train_fault_aware_v2.py --workers "$WORKERS" $QUICK_FLAG

step "10/13 Robustness suite again (adds v2 and the +filter agents; cached cells reused)"
"$PY" scripts/run_fault_suite.py --workers "$WORKERS"

step "11/13 Figures, tables and results/summary.md"
"$PY" scripts/make_plots.py

step "12/13 GIFs for the README"
"$PY" scripts/record_media.py

step "13/13 Export to the website and check JS parity"
"$PY" scripts/export_web.py
if command -v node >/dev/null 2>&1; then
  "$PY" tests/web_parity/compare_agents.py
else
  echo "Node.js not found: skipping the JS parity check (live mode keeps its default label)."
fi

printf '\nDone. Open results/summary.md, or serve docs/ with: python -m http.server -d docs\n'
