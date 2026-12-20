# Decision: the metric set of the first report

Decided on 2026-12-20, while the models were training and before any of them was scored. It applies to the report on the [20-hour training design](../../training/decisions/2026-12-19-twenty-hour-design.md) (the file is on `feat/fine-tuning`). The other candidate metrics stay implemented and can return later (section 3).

**The research question of the report:** does training on lasting edits (arm B) change a model's trajectory metric more than its end-state metric, compared with training on the next state (arm A)?

With two arms, three seeds and about 45 test developers, only one claim can be tested properly. So the set has two main metrics and one tested quantity. Everything else explains or guards that result.

## 1. The set

| Role | Metric | What it tells us |
|---|---|---|
| **Main, trajectory** | Stable F1, k = 4 (`S`) | Does the model predict the edits that last? |
| **Main, end-state** | Edit F1, h = 1 (`F`) | Does it predict the next edit? |
| **Tested quantity** | `I = (S_B − S_A) − (F_B − F_A)`, and again at an equal number of edits | Does arm B gain more on the first than on the second? |
| Training check | Stable F1, k = 2 | Did arm B learn its labels? It uses their rule, so it is never evidence for the claim. |
| Second trajectory view | Future@W (W = 3, k = 2) | Does the prediction match lasting work that comes later? Its first step is arm B's label rule. |
| Explains the main two | Precision and recall of both; location F1; content F1 | Fewer edits or better edits? Wrong place or wrong text? |
| Safeguards | Coverage; predicted blocks per example; share of unchanged predictions; work reduction | Missing outputs, editing less, and edits that leave more work than making none (below 0) |
| Strict view | Exact match, h = 1 | Is the whole file right? |

**Rules for using it**

- Only `I` is tested. All other numbers are descriptive and carry no claim.
- The interval of `I` is at the **99%** level. At 97.5%, the claim rule reports an effect that does not exist 4.1% of the time, against a target of 2.5%. At 99% it is 2.2% ([notebook 12](../findings/12_report_metrics_on_decode.md)).
- Levels of stable F1 and edit F1 are not compared with each other. A perfect next-edit prediction scores 1.00 on edit F1 and about 0.53 on stable F1.
- "Lasting" means *kept exactly*. Most edits that do not last are revised later, not undone, and the report says so.

**Why k = 4.**

- It is further from arm B's label rule (k = 2) than k = 3, so it is the more independent test.
- [P7](../findings/07_P7_capture.md) preferred k = 3 over k = 2 because of duplicate captures. The data export collapses those.
- On training and validation data, k = 3 is only slightly more precise.

## 2. What the report may say

| Result | Wording |
|---|---|
| `I` meets the claim rule, also at an equal number of edits | Arm B gains more (or less) on lasting edits than on next edits, for this family, test set and training budget. |
| `I` meets it only before the control | Arm B edits less. This is no evidence about *which* edits last. |
| `I` does not meet it | Not resolved. Give the interval and the smallest detectable effect. Never "no effect". |

An unresolved result is likely: the smallest detectable effect is about 0.03 to 0.08 in F1. The two families are not compared with each other.

## 3. Left out of this report

| Metric | Why | What would bring it back |
|---|---|---|
| FIR, unnecessary lines | No value: the export collapses repeated states, so every target has an edit | Data with real no-edit targets |
| Durability, survival, rollback, line burden, lead, LeadLines | They leave out predictions without edits, so they favour a model that edits less ([P6](../findings/06_P6_horizon.md)). Arm B is taught to edit less. | Arms that edit equally often, or a comparison on common support. Survival and LeadLines also need a local work clock ([P4](../findings/04_P4_nuisance.md)). |
| Terminal F1 | It depends on where the recording ends, and has a high design effect ([P9](../findings/09_P9_estimability.md)) | Validated end states |
| ExactWithin, worsening rate | They add little. ExactWithin reverses edit F1's ranking on 1% of model pairs, so it acts as an immediate metric. Worsening rate ranks models almost like work reduction, ρ = 0.98 ([P10](../findings/10_P10_persistence_rankings.md), [scorecard](../findings/11_scorecard.md)) | A question about timing tolerance, or about how often edits do harm |
| Line Jaccard | A negative control: unchanged code dominates it ([P3](../findings/03_P3_sensitivity.md), [P4](../findings/04_P4_nuisance.md)) | Not planned |

## 4. Use of test data

- **This decision** rests on the simulated assessments, on training and validation data, and on how the export is built. The only facts about the test split it uses are the two numbers of test developers (43 and 47), to set the sample size in notebook 12.
- **During planning,** summary counts of the recorded test states (how long edits last, anchors per developer) were looked at once, without any model output. No choice here uses them.
- **The training design** (its section 5) estimated the effect of editing less, and the detectable effect, from the edit-block counts of the test anchors. The main metrics were set in that same document. It used no model output.

## 5. Known limits

- `retention_v1` decides which edits last, and it has not been checked by hand on real code. This is the most useful next step, on training or validation edits.
- Notebooks 00–11 rest on simulated trajectories, where edits are mostly undone and seldom revised. Real edits are mostly revised.
- The false-alarm rates come from synthetic predictions on real developer sizes.
