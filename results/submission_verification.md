# CMP4501 submission verification

Verified on December 13, 2026. The local additions are ready for review; GitHub inline video
uploads and the group's own commit, push and submission remain manual.

## Instructor requirements

| Requirement | Status | Evidence |
|---|---|---|
| Environment and Problem | COMPLETE | Existing observations, actions and objective preserved. |
| Method and Mathematical Equations | COMPLETE | Existing DQN, Double DQN and Dueling explanations preserved. |
| Reward and Penalty Design | COMPLETE | Dedicated README section, component table and equations verified against Gymnasium source; original reward preserved. |
| Exploration Strategy | COMPLETE | Dedicated README section, five verified schedules, epsilon-greedy equations and independent comparison figure. |
| Experiments and Comparisons | COMPLETE | Existing tables, figures and findings preserved. |
| Results and Metrics | COMPLETE | Existing experimental metrics and conclusions preserved. |
| Training Progress Videos | PARTIALLY COMPLETE | Three verified MP4s, provenance and valid README download links ready; inline GitHub attachment upload remains manual. |
| Installation, Training and Evaluation | COMPLETE | Existing commands preserved; independent recording and plot commands added. |

## Generated recordings

One new demonstration run, training seed **0**, evaluation seed **1000000**. All checkpoints
come from that run, use greedy actions and have identical initial observations. The original
DQN architecture, hyperparameters, reward and evaluation schedule were retained. Only the
output root changed. These are demonstration episodes, not replacements for experimental
results; no episode was selected by outcome.

| File | Training steps | Actual return | Outcome | Bytes | Duration |
|---|---:|---:|---|---:|---:|
| [early.mp4](media/training/early.mp4) | 10,000 | -500.428 | Crashed | 45,525 | 10.00 s |
| [middle.mp4](media/training/middle.mp4) | 250,000 | 56.506 | Crashed | 63,974 | 10.00 s |
| [final.mp4](media/training/final.mp4) | 500,000 | 299.175 | Landed | 79,181 | 10.00 s |

Full episodes last 1.60, 2.46 and 4.46 seconds respectively, followed by a hold on the genuine
labelled terminal frame. All are H.264/yuv420p, 640 × 512, 25 fps, and below 10 MB. Complete
FFmpeg decoding passed for each. No checkpoint-step adjustments were necessary.

Exact values, checkpoint hashes, seeds and recording settings are in
[training_media_log.json](media/training/training_media_log.json). The
[run manifest](media/training/demonstration_run.json) records configuration and runtime versions.

## README and new files

README additions: course/semester/group/environment, the team in the requested order, Reward
and Penalty Design, Exploration Strategy, Training Progress Videos, and updated contents.
The unfinished credit placeholder was removed. The original title, badges, introduction,
equations, tables, figures, findings, license, acknowledgements and live demo link remain intact.

New submission files:

- `scripts/plot_exploration_schedule.py`
- `scripts/record_training_progress.py`
- `results/figures/exploration_schedule.png`
- `results/media/training/`: 17 new files comprising three MP4s, three stage metadata files,
  a run manifest, combined media log, three exact-step checkpoints and six original Trainer
  output files (configuration, episode/evaluation logs, best/last checkpoints and final evaluation).
- `results/submission_integrity.json`
- `results/submission_verification.md`

The approved dependency setup used an isolated Python 3.11 environment outside the project.
Existing dependency installations, configuration files and requirement lists were untouched.

## Preservation and validation

SHA-256 checks cover all **217 pre-existing files**: README.md is the only changed original;
the other **216** are unchanged, including all five promoted models, source, configurations,
tests, experimental results, figures, GIFs and website files. Reversing only the requested
README additions, contents updates and placeholder removal reproduces the original report.
All **87** README file links resolve. New math uses GitHub-compatible dollar delimiters.
The new plot was visually reviewed, its five configuration schedules checked, and its
overwrite refusal tested. Rendering, encoder, syntax, full training/recording, media hashes,
metadata consistency and video overlays were checked. No existing tests were modified.

The [GitHub repository](https://github.com/egeakici/resilient-lunar-lander) was verified public.
This supplied local folder has **no `.git` directory**: `git status` and a normal Git diff
are unavailable, and no repository was initialized. A complete README comparison using
`git diff --no-index` shows **225 inserted / 12 removed lines**, limited to the requested
changes; its whitespace check is clean. There are **22 newly created submission files**.
The integrity JSON lists the protected-file hashes and new-file inventory.

One pre-existing comment inconsistency was left unchanged:
`configs/faults/fault_aware_v2.yaml` describes the baseline learning rate as `1e-4`, whereas
`configs/base.yaml` actually specifies `6.3e-4`. This does not change the verified schedules
or the demonstration configuration.

## Manual actions and remaining blockers

1. Transfer README.md and the new files into the group's actual Git checkout, review them,
   and commit/push personally. This archive cannot supply Git working-tree history.
2. Edit README.md on github.com and drag **early.mp4**, **middle.mp4** and **final.mp4** into
   their labelled slots under **GitHub inline video upload: manual step**. Replace each
   comment with the actual attachment URL inserted by GitHub, on its own line. Keep the
   download links and measured results. No attachment URLs were fabricated.
3. Confirm the inline players render, then submit the public repository link manually before
   December 25, 2026, 23:59. The SharePoint submission sheet was not modified.

No existing source code, models, configurations, experiments, tests or website files were
changed. No commit, push, remote README edit or submission was performed.
