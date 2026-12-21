# Findings: the Qwen run

Qwen2.5-Coder-1.5B in bf16 on Colab (one NVIDIA L4, 23.7 GB), on 2026-12-20. Training and scoring ran on commit `2a59c18`, and the analysis on the code of `874dd7b`, as for DeepSeek. The design is in [`decisions/2026-12-19-twenty-hour-design.md`](../decisions/2026-12-19-twenty-hour-design.md), and the decision files of `02_train` are in [`decisions/qwen/`](../decisions/qwen/). The executed `02_train`, with the merge check as an extra cell after the setup cells, is [`02_train-qwen-2026-12-20.ipynb`](02_train-qwen-2026-12-20.ipynb). Section 6 holds the result. Every other section holds raw measurements.

## 1. Timeline (EST)

`02_train` on Colab records no clock times, so the training durations come from the run files (sections 2 and 3). The scoring times come from the executed evaluation notebooks in `scoring/logs/`.

| Time | Step |
|---|---|
| by 15:46 | Training complete, and the merge check done (section 5). The executed `02_train` was saved at 15:46 |
| 17:35 | `03_score` starts with the timing run |
| 17:40 | The base model's scoring starts |
| 21:07 | The last model's scoring starts |
| 21:38 | Scoring complete |

## 2. Smoke test

| Measure | Value |
|---|---:|
| Training, s per example (microbatch 1) | 0.582 |
| Validation, s per example | 0.178 |
| Examples per hour, with validation every 1,008 examples | 5,749 |
| Peak reserved memory, worst example | 17.70 of 23.66 GB |
| Stop and resume | identical state |
| LoRA parameters | 18,464,768 |
| Hours | 0.11 |

## 3. Training

**Search.** 1,008 examples (63 steps) per trial, 0.19 hours each. Changed-token validation NLL at the end of each trial:

| Rate | Arm A | Arm B |
|---|---:|---:|
| 3e-5 | **0.6568** | 0.6112 |
| 1e-4 | 0.6576 | **0.6048** |
| 3e-4 (extra trial, because 1e-4 won the grid) | | 0.6180 |

3e-5 won in arm A, the lowest rate of the design. 1e-4 won in arm B, and the extra trial at 3e-4 was worse.

**Budget.** E = 9,984 examples per main run (624 steps), about 1.64 passes over the 6,076 anchors (pass cap 2). Hours used before the main runs: 1.07 (smoke test and five trials).

**Main runs.** Changed-token validation NLL at each check, by examples seen:

| Run | 1,008 | 2,016 | 3,024 | 4,032 | 5,040 | 6,048 | 7,056 | 8,064 | 9,072 | 9,984 | Plateau flag | Hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| A-s0 | 0.6568 | 0.6351 | 0.6422 | 0.6417 | 0.6369 | 0.6394 | 0.6387 | 0.6319 | 0.6384 | 0.6314 | yes | 1.88 |
| B-s0 | 0.6048 | 0.5863 | 0.5959 | 0.5906 | 0.5828 | 0.5914 | 0.6064 | 0.5949 | 0.5996 | 0.5990 | yes | 1.87 |
| A-s1 | 0.6504 | 0.6380 | 0.6383 | 0.6398 | 0.6360 | 0.6361 | 0.6376 | 0.6362 | 0.6388 | 0.6370 | yes | 1.87 |
| B-s1 | 0.6022 | 0.5872 | 0.6013 | 0.5826 | 0.5825 | 0.5868 | 0.5993 | 0.6015 | 0.6109 | 0.5994 | yes | 1.87 |
| A-s2 | 0.6521 | 0.6449 | 0.6400 | 0.6368 | 0.6347 | 0.6344 | 0.6408 | 0.6370 | 0.6328 | 0.6311 | yes | 1.87 |
| B-s2 | 0.5866 | 0.5896 | 0.5976 | 0.5840 | 0.5859 | 0.5929 | 0.6038 | 0.5933 | 0.5940 | 0.5995 | yes | 1.86 |

- The seed-0 runs continued their winning trials, so their first check is the trial's, and their hours include the trial's 0.19.
- bf16 needs no loss scaling: the loss scale stayed at 1.0. No step was skipped in any of the 11 runs (4,059 optimizer steps).
- Mean step time 9.40 to 9.48 s (16 examples). Peak reserved memory 5.36 to 14.08 GB.
- Arm A and arm B are validated on their own labels, so their NLLs are not comparable with each other.

## 4. Scoring

| Measure | Value |
|---|---:|
| Test anchors with 4 observed later steps | 1,437 |
| Timing run (base model, 100 examples, batch 16, longest file first) | 2.76 s per example |
| Projected for all anchors × 7 models, 15% spare | 8.9 h, over the 6 h budget |
| Subset drawn (`per_developer`, seed 0) | **972 anchors, 47 developers** |
| Failed or skipped generations | 0 |

| Model | base | A-s0 | B-s0 | A-s1 | B-s1 | A-s2 | B-s2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Minutes | 36.2 | 36.3 | 30.9 | 35.8 | 32.0 | 34.4 | 31.3 |
| s per example, wall clock | 2.23 | 2.24 | 1.91 | 2.21 | 1.98 | 2.13 | 1.93 |
| Mean output tokens | 555 | 561 | 536 | 557 | 539 | 552 | 537 |
| Outputs that hit `max_new_tokens` | 4.9% | 5.0% | 1.7% | 4.2% | 2.3% | 3.8% | 2.0% |

The seven models took 4.0 hours with their scoring notebooks, against 5.2 projected without the spare. By wall clock, the timing run took 3.13 s per example (2.76 from the batch durations, which the plan uses), and every scored model between 1.91 and 2.24 on the 972 anchors.

## 5. Merge check

Validation set of each arm, changed-token NLL, on the seed-0 main runs. The cell is the one in [`findings-deepseek-run.md`](findings-deepseek-run.md), section 5. The limit, set before the check: merging may change the NLL by at most 5% of what training gained over the base model.

| Run | Base model | Recorded in training | Unmerged | Merged into bf16 | Change as share of the gain |
|---|---:|---:|---:|---:|---:|
| A-s0 | 0.6799 | 0.6314 | 0.6314 | 0.6317 | 0.53% |
| B-s0 | 0.6134 | 0.5990 | 0.5990 | 0.5995 | 3.13% |

Merging is harmless for Qwen. The unmerged values equal the values recorded in training.

## 6. Result (`04_compare_arms`)

**Each model.** `S` = stable F1 at k = 4, `F` = edit F1 at h = 1.

| Model | S | F | Blocks per valid example | Unchanged predictions | Valid outputs |
|---|---:|---:|---:|---:|---:|
| base | 0.027 | 0.057 | 0.500 | 67.0% | 95.1% |
| A-s0 | 0.109 | 0.179 | 1.029 | 26.2% | 95.0% |
| B-s0 | 0.101 | 0.155 | 0.718 | 39.5% | 98.3% |
| A-s1 | 0.112 | 0.180 | 0.980 | 28.0% | 95.8% |
| B-s1 | 0.095 | 0.142 | 0.771 | 42.9% | 97.7% |
| A-s2 | 0.107 | 0.176 | 1.015 | 29.5% | 96.2% |
| B-s2 | 0.092 | 0.133 | 0.601 | 50.3% | 98.0% |

**The main test.** 99% developer-cluster bootstrap, 10,000 replicates.

| Effect | Estimate | 99% interval | Seed 0 | Seed 1 | Seed 2 | Claim rule met |
|---|---:|---|---:|---:|---:|---|
| S, B − A | −0.0116 | −0.0287 to +0.0046 | −0.0059 | −0.0145 | −0.0144 | no |
| F, B − A | −0.0324 | −0.0527 to −0.0144 | −0.0206 | −0.0352 | −0.0415 | yes |
| **I** | **+0.0208** | **+0.0092 to +0.0319** | +0.0148 | +0.0207 | +0.0271 | **yes** |
| I, equal number of edits | −0.0036 | −0.0160 to +0.0090 | −0.0099 | +0.0021 | −0.0029 | no |

Smallest detectable effect at this level (80% power): 0.015 for `I`, 0.022 for S and 0.025 for F.

**Observed.** `I` is positive in all three seeds and its interval excludes 0, so the claim rule is met. At an equal number of edits, `I` is close to 0, its sign differs between seeds, and its interval includes 0, so the rule is not met there. The verdict of the notebook is "the interaction holds, but not at an equal number of edits: the finding is that one arm edits less". In the wording of the report's metric set (section 2 of `metric-assessment/decisions/2026-12-20-report-metric-set.md`): arm B edits less, and this is no evidence about *which* edits last. Arm B is lower than arm A on both metrics, and the end-state difference is resolved.

**Interpretation, not tested.** Arm B predicts fewer edit blocks (0.601 to 0.771 per valid example, against 0.980 to 1.029) and leaves the file unchanged more often (39.5% to 50.3%, against 26.2% to 29.5%). Its outputs are also valid more often and hit `max_new_tokens` less often. With both arms thinned to the same number of edits, the gain of arm B on `S` relative to `F` disappears. This is consistent with the gain coming from editing less, not from choosing the edits that last.
