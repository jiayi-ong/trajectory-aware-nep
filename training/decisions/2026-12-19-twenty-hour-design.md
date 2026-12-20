# Decision: a 20-hour design on `de-v2.0-dedb4b9b020f`

Decided on 2026-12-19, before any real training run and before any model was scored. It amends the [training design](../../docs/superpowers/specs/2026-12-18-sft-training-target-design.md) ("spec N" below). Where the two differ, this file holds. Everything not named here stays as in the spec.

## 1. What forced the change

- **Arm B's labels.** On the training anchors that fit the token budgets, arm B's label is the unchanged file for 52.7% (DeepSeek) and 51.4% (Qwen). The stop rule allows 25% (spec 5.12). Arm B would mostly learn to make no edit.
- **Time.** Training and scoring together have 20 hours of real time, from 00:00 EST on 20 December 2026. The GCP T4 and the Colab L4 run in parallel. GCP allows one GPU at a time, so more GPU hours cannot be bought.
- **Speed.** The T4 needed 1.70 s per training example in the test run, against about 0.67 s assumed in spec 5.8. Two passes for DeepSeek would take more than 60 hours.
- **Data.** Training uses the export `de-v2.0-dedb4b9b020f`, built from the data-engineering run `de-v2.0-labels-run_0007`. Data engineering is not changed. A coarser clock was rejected: it would cost about 70% of the anchors.

## 2. Decisions

| # | Setting | Spec | Now |
|---|---|---|---|
| 1 | Training and validation anchors | Both labels fit the budgets | Also: arm B's label keeps at least one edit block |
| 2 | Stop rule, arm B's label rule | 25%; a block is kept if it is still in place at every offset up to k = 2 | Both unchanged |
| 3 | Microbatch | 2 (DeepSeek), 4 (Qwen) | 1 for both |
| 4 | Validation | 500 anchors, every 1,000 examples | 250 anchors, every 1,008 examples |
| 5 | Learning-rate search | 1e-5, 3e-5, 1e-4 on 2,000 examples; 3e-4 if 1e-4 wins | 3e-5, 1e-4 on 1,008 examples (63 steps); 3e-4 if 1e-4 wins |
| 6 | Warm-up | 30 steps | 10 steps |
| 7 | Hours per family | 24 or 32 for training, 12 for scoring | 13 for training (1.5 of them margin), 6 for scoring, 1 spare |
| 8 | Main metrics | Deferred | Trajectory: stable F1 at k = 4. End-state: edit F1 at h = 1 |
| 9 | Test anchors | Deferred | Observed for 4 steps. Scoring batches hold 8 (T4) or 16 (L4) examples, longest file first. If scoring all of them does not fit in 6 hours, one subset is drawn, balanced over developers |
| 10 | Test of the interaction | Two separate differences | Their difference, tested directly (section 5) |

The seeds (3 per arm), the rule for the budget E and the cap of 2 passes do not change.

## 3. Arm B: keep the rule, drop the anchors where nothing lasts

Four options were compared on 3,000 Qwen training anchors, drawn at random with seed 0. "Stable F1" scores the label itself as a prediction, at k = 4, on the anchors observed for 4 steps. It shows whether arm B's labels are better than arm A's on the trajectory metric at all.

| Arm B label | Unchanged file | Differs from `y_1` | Python labels that parse | Stable F1, B vs `y_1` |
|---|---:|---:|---:|---:|
| Current rule, all anchors | 52.2% | 85.4% | 99.8% | 0.83 vs 0.48 |
| **Current rule, only anchors with a lasting edit (chosen)** | **0%** | **69.5%** | **99.6%** | **0.83 vs 0.64** |
| Keep only the lines that survive to `y_2` | 3.8% | 85.4% | 88.0% | 0.51 vs 0.48 |
| The next edit as it looks at `y_2` | 1.1% | 94.6% | 82.4% | 0.42 vs 0.48 |

- The two new label rules pass the stop rule but remove the reason for arm B: their labels are hardly better than `y_1` on the trajectory metric, or worse.
- "Python labels that parse" counts only anchors whose `x` and `y_1` both parse.
- Raising the 25% limit was rejected. The comparison would then mix "learns which edits last" with "learns to make no edit".

**Effect on the training anchors, per arm:**

| | DeepSeek | Qwen |
|---|---:|---:|
| Anchors that fit the budgets | 10,333 | 12,502 |
| Removed: no edit block lasts to `y_2` | 5,442 | 6,426 |
| Used | 4,891 | 6,076 |
| Arm B's label differs from `y_1` | 67.8% | 68.7% |
| Edit blocks per anchor, arm A / arm B | 2.64 / 1.76 | 2.83 / 1.90 |

**What this costs:**
- The choice of training anchors uses `y_2`. This is the same for both arms, so it is not a difference between them.
- Neither arm sees an anchor whose whole next edit is undone or revised. The training anchors have more edit blocks than the average anchor that fits the budgets: 2.6 against 1.9 (DeepSeek) and 2.8 against 2.0 (Qwen).
- Test anchors are **not** filtered this way. The training and test populations therefore differ.
- The unchanged-file share is now 0 by construction, so passing that condition of the stop rule is no evidence. The share of differing labels is the number to read.

## 4. Training settings

- **Microbatch 1.** One sequence at a time needs no padding. The mean cost per example on the DeepSeek anchors is 1,469 tokens, against 1,564 with a microbatch of 2 grouped by length and 1,878 without grouping. So grouping is not needed. The update does not depend on the microbatch (spec 5.7).
- **Qwen could not use 4.** A microbatch above 1 keeps logits from its shortest prompt on. For Qwen's vocabulary of 151,936 that is 11.8 GB for one tensor in the worst case at 4, and 5.9 GB at 2; the loss needs about three such tensors. At 1 it is 0.6 GB.
- **Validation anchors 250.** Only about 520 DeepSeek validation anchors meet decision 1, and validation costs half as much.
- **Search.** The planned search would take about 5 of DeepSeek's 13 hours. The rate 1e-5 is dropped because the main runs have only a few hundred steps. The selection rules of spec 5.6 stay. The two arms may still get different rates, as in the spec.
- **Warm-up.** 30 steps would be 480 of a trial's 1,008 examples.
- **Budget.** E is computed by the rule of spec 5.8 from the measured speed. Expected for DeepSeek: 3,300 to 3,700 examples per run, about 0.7 pass. The speed at a microbatch of 1 was not measured when this was decided.
- **If a pair of runs is unfinished at 14:00 EST,** training stops, and only complete pairs are scored (spec 5.9).

## 5. What may be claimed

`training/notebooks/04_compare_arms.ipynb` does the calculations of this section, with `src/nep_train/interaction.py`.

**The main quantity,** for each family, with `S` = stable F1 at k = 4 and `F` = edit F1 at h = 1:

```
I = (S_B − S_A) − (F_B − F_A),   averaged over the three seeds
```

A positive `I` means that training on lasting edits helps the trajectory metric more than the end-state metric. Spec 5.11 avoided such a difference because the two metrics have different scales. Here both are F1 scores of the same predicted edit blocks, and stable F1 uses a subset of edit F1's reference blocks. Reading two separate significance results instead would not test whether the two effects differ.

**The interval.** A developer-cluster bootstrap (`evaluation/methods/paired_tests.md`). Each replicate draws the same developers for both metrics, both arms and all seeds. The level is **99%** (amended on 2026-12-20, section 8), so that the two families together stay near 5%.

**The rule.** The interaction is claimed for a family only if both hold:
1. the interval of `I` excludes 0;
2. `I` has the same sign in all three seeds.

The second condition alone is weak: without any effect, three seeds agree in sign 25% of the time.

**Control for editing less.** Arm B is taught to make fewer edits. Fewer edits alone can produce a positive `I`. A calculation with the block counts of the test anchors and 1.2 predicted blocks per anchor gives:

| Edits dropped at random | Change in edit F1 | Change in stable F1 | `I` |
|---|---:|---:|---:|
| 15%, if 10% of predicted blocks match | −0.008 | −0.002 | +0.005 |
| 33%, if 10% match | −0.018 | −0.006 | +0.012 |
| 15%, if 25% match | −0.019 | −0.006 | +0.013 |
| 33%, if 25% match | −0.045 | −0.016 | +0.030 |

So `I` is computed a second time after thinning: the arm with more predicted blocks loses blocks at random until both arms predict the same number. The random draw is seeded and repeated, and the results are averaged.
- If the claim holds in both versions, arm B learned something about **which** edits last.
- If it holds only before thinning, the finding is that arm B edits less, and nothing more.

**What can be detected.** A simulation on the test anchors gives the smallest `I` that would be found 80% of the time at the 5% level: about 0.014 to 0.019 for DeepSeek and 0.009 to 0.012 for Qwen when every test anchor is scored, and about 0.017 to 0.025 with 400 anchors. These values are optimistic, and section 8 gives larger ones. They assume a model skill of 10% or 25% and no difference between developers in the arm effect, and the level of the claim rule needs a larger effect. The T4 scores about 480 DeepSeek test anchors in 6 hours ([measured](../findings/findings-rehearsal-and-scoring-speed.md)), so for DeepSeek the values for 400 anchors are the closer guide. If nothing is resolved, the result is reported with the detectable effect computed from the real scores, not as "no effect".

**Also reported:** each metric's own difference with its interval, stable F1 at k = 2 (it shares arm B's label rule, so it only shows that arm B learned its labels), the predicted blocks per anchor, the share of unchanged predictions, and the plateau flags.

## 6. Known limits

- The result holds for this short training budget. Most runs will probably not have reached a plateau.
- Few test developers have 4 observed steps: 43 with 865 anchors for DeepSeek, and 47 with 1,437 anchors for Qwen. A few of them supply many anchors. The intervals may be slightly too narrow.
- Three seeds give only a rough idea of the variation between runs.
- Families are not compared with each other: model, GPU and precision differ together.
- The export uses pilot labels, and `retention_v1` has not been checked by hand on this data.

## 7. Considered and left out

- **Grouping by length:** a microbatch of 1 already removes all padding.
- **No search, one fixed rate:** about 700 to 1,000 more DeepSeek examples per run, but nothing would show that the rate suits the models.
- **Turning off gradient checkpointing:** probably faster, but its memory use was not measured.
- **More seeds:** they would shorten every run further.
- **Scoring after the 20 hours:** E would be about 70% larger, but there would be no answer in time.

## 8. Amendment of 2026-12-20: the interval level and the reported metrics

Decided while the models were training and before any of them was scored. It changes the analysis only: not the training, the test anchors, the two main metrics or the scoring settings.

**The interval of `I` is at the 99% level, not 97.5%.** With about 45 developers, the percentile interval is too narrow. In simulated test sets without any true effect, the full claim rule of section 5 still reports one this often:

| Level | False alarms, mean of six settings | Range |
|---|---:|---:|
| 97.5% | 4.1% | 3.3–4.6% |
| 98.5% | 2.8% | 2.4–3.2% |
| **99%** | **2.2%** | 2.0–2.6% |
| 99.5% | 1.5% | 1.0–1.8% |

The target is 2.5% per family. The level is the lowest of the four that meets it on average, a rule written before the full run.

**The smallest effect that can be found** is about 0.03 to 0.08 in F1 at this level, depending on how much the arm effect varies between developers. An unresolved result is therefore likely, and is reported with its detectable effect.

**Data.** The simulation uses the real developer sizes and edit-block counts of the training and validation splits, with synthetic predictions. From the test split it uses only the number of developers (section 6). It is `metric-assessment/notebooks/12_report_metrics_on_decode.ipynb` on `feat/evaluation`.

**Secondary metrics.** `04_compare_arms` also reports precision and recall of the two main metrics, location F1, content F1, Future@W, work reduction and exact match. They are descriptive. The full set, and the reasons for what is left out, are in `metric-assessment/decisions/2026-12-20-report-metric-set.md` on `feat/evaluation`.
