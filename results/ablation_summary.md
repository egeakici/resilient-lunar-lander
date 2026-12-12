# Ablation summary

Final evaluation: 100 greedy episodes of each run's `best.pt`, averaged over seeds. 'Steps to 200': first periodic evaluation (10 episodes) with mean return ≥ 200.

| variant | seeds | final mean return | std (seeds) | 95% CI ± | success rate | seeds solved (≥200) | steps to 200 (mean) | seeds reaching 200 | wall-clock (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| double | 3 | 256.30 | 15.68 | 38.95 | 0.91 | 3 | 156666.67 | 3 | 21.46 |
| double_dueling | 3 | 266.75 | 5.30 | 13.17 | 0.92 | 3 | 153333.33 | 3 | 18.43 |
| dqn | 3 | 268.22 | 7.97 | 19.79 | 0.95 | 3 | 143333.33 | 3 | 19.01 |
| dueling | 3 | 270.65 | 2.55 | 6.35 | 0.95 | 3 | 166666.67 | 3 | 29.16 |

**Selected baseline:** `dqn` (seed 2).
