# Fine-tuning stability diagnostics (v2)

Made by `python scripts/diagnose_finetune.py` from the runs in `runs/diag_v2/`. These are **short single-seed diagnostics** (80k steps unless noted, validation on 20 clean episodes and 10 episodes per fault cell every 10k steps), used only to choose stable fine-tuning settings; they are not results. Clean success on 20 episodes has a wide confidence interval (one failure = 5 points).

Step 0 is `models/baseline.pt` itself, so every run starts from the same numbers.

| run | question | inputs | lr | target interval | tau | input-layer lr scale | min clean success (after step 0) | evals below 95% clean |
|---|---|---|---|---|---|---|---|---|
| `lr1e-4` | baseline's own settings | 8 | 0.0001 | 1000 | 1 | 1 | 60% | 4/8 |
| `lr1e-4_40k` | same in 40k steps (faster epsilon decay and curriculum) | 8 | 0.0001 | 1000 | 1 | 1 | 0% | 3/4 |
| `lr1e-4_soft` | soft target updates | 8 | 0.0001 | 1000 | 0.005 | 1 | 60% | 4/8 |
| `lr3e-5` | smaller learning rate | 8 | 3e-05 | 1000 | 1 | 1 | 85% | 3/8 |
| `lr1e-5` | even smaller learning rate | 8 | 1e-05 | 1000 | 1 | 1 | 90% | 3/8 |
| `lr3e-5_t4k` | plus slower target updates (v2 setting) | 8 | 3e-05 | 4000 | 1 | 1 | 85% | 1/8 |
| `memory_lr3e-5_t4k` | v2 setting on the 96-input network | 96 | 3e-05 | 4000 | 1 | 1 | 10% | 7/8 |
| `memory_inlr` | input-layer learning rate x 1/8 | 96 | 3e-05 | 4000 | 1 | 0.125 | 0% | 5/8 |
| `mem_in32` | input-layer learning rate x 1/32 | 96 | 3e-05 | 4000 | 1 | 0.03125 | 75% | 2/8 |
| `mem_noact` | observations only (are the actions the problem?) | 64 | 3e-05 | 4000 | 1 | 0.125 | 80% | 4/8 |
| `mem_lr1e-5` | smaller learning rate (v2 memory setting) | 96 | 1e-05 | 4000 | 1 | 0.125 | 80% | 2/8 |

## Validation curves

Clean success and robustness score (mean landed rate over the validation fault cells) at each validation point.

`lr1e-4`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  95% 100%  95%  85%  85%  70%  60%
robust score   48%  55%  49%  52%  49%  59%  45%  39%  41%
```

`lr1e-4_40k`

```
step            0k  10k  20k  30k  40k
clean succ.    95% 100%   0%  30%  80%
robust score   48%  50%  11%  39%  38%
```

`lr1e-4_soft`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  95%  60%  70%  65% 100%  95%  70%
robust score   48%  55%  44%  50%  50%  49%  48%  50%  45%
```

`lr3e-5`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  85% 100% 100%  95%  90%  90%  95%
robust score   48%  48%  48%  54%  52%  56%  54%  51%  46%
```

`lr1e-5`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  90%  95%  90%  90% 100% 100% 100%
robust score   48%  51%  45%  50%  48%  51%  52%  51%  57%
```

`lr3e-5_t4k`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  95%  85% 100%  95% 100% 100% 100%
robust score   48%  48%  40%  52%  49%  49%  55%  50%  52%
```

`memory_lr3e-5_t4k`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  65%  60%  10%  10%  10%  35%  25%
robust score   48%  46%  18%  22%  15%   8%  16%  20%  25%
```

`memory_inlr`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  70%  95%   0%  95%  55%  75%  30%
robust score   48%  48%  36%  46%  15%  48%  25%  49%  11%
```

`mem_in32`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  75%  95% 100%  95% 100% 100%  85%
robust score   48%  46%  38%  44%  36%  45%  46%  42%  42%
```

`mem_noact`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  80% 100% 100% 100%  90%  90%  85%
robust score   48%  48%  49%  48%  46%  52%  60%  60%  54%
```

`mem_lr1e-5`

```
step            0k  10k  20k  30k  40k  50k  60k  70k  80k
clean succ.    95% 100%  80%  80% 100% 100% 100% 100% 100%
robust score   48%  51%  42%  32%  44%  46%  52%  51%  49%
```

## What was chosen and why

- **fault_aware_v2** uses `lr3e-5_t4k`: it had the fewest evaluations below 95% clean success of the 8-input runs. With the baseline's own learning rate the policy lost the clean task: gradually in `lr1e-4` and abruptly in `lr1e-4_40k` (same settings, only the schedule is twice as fast), where it learned to hover until the time limit.
- **fault_aware_v2_memory** uses `mem_lr1e-5`: with the v2 setting the 96-input network collapsed; scaling the input layer's learning rate alone was not enough, and dropping the action one-hots (`mem_noact`) did not remove the dips either, so the actions are not the only cause. With lr 1e-5 (input layer x 1/8) the dips were early and clean success stayed at 100% for the rest of the run. This is one seed over 80k steps: the full 400k-step runs may still drift, which is why the robust checkpoint selection below matters most for this agent.
- Whatever happens in a full run, robust checkpoint selection keeps the best eligible checkpoint, and step 0 (the baseline itself) is always a candidate, so a collapse late in training cannot make the selected model worse than the baseline on the validation set.
