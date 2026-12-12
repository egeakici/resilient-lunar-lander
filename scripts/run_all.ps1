# Run the whole pipeline, sequentially, from the repository root (Windows PowerShell).
#
#   .\scripts\run_all.ps1                 # full budget (see README for runtimes)
#   .\scripts\run_all.ps1 -Quick          # reduced-step profile (configs/quick.yaml)
#   .\scripts\run_all.ps1 -Workers 6      # parallel training/evaluation processes
#
# Activate the virtual environment first (.\.venv\Scripts\Activate.ps1).
# Every step is resumable: finished training runs and cached fault-suite cells are skipped,
# so the script can simply be restarted after an interruption.
param(
    [int]$Workers = 4,
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$quickArgs = @()
if ($Quick) { $quickArgs = @("--quick") }

function Invoke-Step {
    param([string]$Title, [string[]]$Arguments)
    Write-Host ""
    Write-Host "==> $Title" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Step failed (exit code $LASTEXITCODE): $Title" }
}

Invoke-Step "1/13 Check the environment" @("scripts/check_env.py")
Invoke-Step "2/13 Baselines: random and heuristic, 100 episodes each" @(
    "scripts/evaluate.py", "--agent", "random", "--agent", "heuristic", "--episodes", "100",
    "--out", "results/baselines.csv", "--summary-out", "results/baselines.md")
Invoke-Step "3/13 Round 1: ablation (4 variants x 3 seeds)" (
    @("scripts/run_ablation.py", "--workers", "$Workers") + $quickArgs)
Invoke-Step "4/13 Select the baseline variant -> models/baseline.pt" @("scripts/select_baseline.py")
Invoke-Step "5/13 Round 2: fault-aware v1 training (2 agents x 3 seeds)" (
    @("scripts/train_fault_aware.py", "--workers", "$Workers") + $quickArgs)
Invoke-Step "6/13 Robustness suite (baseline, v1, references)" @(
    "scripts/run_fault_suite.py", "--workers", "$Workers")
# The diagnosis (results/fault_analysis.md) gives the severity caps and validation cells that
# configs/faults/fault_aware_v2.yaml uses; check them if the numbers change.
Invoke-Step "7/13 Figures, fault analysis and results/summary.md" @("scripts/make_plots.py")
Invoke-Step "8/13 Sensor-filter tuning on the validation seeds" @("scripts/tune_filter.py")
Invoke-Step "9/13 Round 3: fault-aware v2 fine-tuning (2 agents x 3 seeds)" (
    @("scripts/train_fault_aware_v2.py", "--workers", "$Workers") + $quickArgs)
Invoke-Step "10/13 Robustness suite again (adds v2 and the +filter agents; cached cells reused)" @(
    "scripts/run_fault_suite.py", "--workers", "$Workers")
Invoke-Step "11/13 Figures, tables and results/summary.md" @("scripts/make_plots.py")
Invoke-Step "12/13 GIFs for the README" @("scripts/record_media.py")
Invoke-Step "13/13 Export to the website" @("scripts/export_web.py")

if (Get-Command node -ErrorAction SilentlyContinue) {
    Invoke-Step "JS parity check (live vs replay mode)" @("tests/web_parity/compare_agents.py")
} else {
    Write-Host "Node.js not found: skipping the JS parity check." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done. Open results/summary.md, or serve docs/ with: python -m http.server -d docs"
