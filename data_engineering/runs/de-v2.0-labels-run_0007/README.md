# Run note: `de-v2.0-labels-run_0007`

Date: 2026-12-19. This note covers the whole data-engineering run, notebooks 01 to 12. Read it before training on the
data or reporting results from it.

## 1. At a glance

| | |
|---|---|
| **What it is** | The first complete run of the suite, with the LLM labels of `run_0007` |
| **Export** | `data/processed/nep_de_v2/de-v2.0-dedb4b9b020f/`: 3,212 trajectories, 37,277 anchors, 1,130 developers |
| **Sound for** | Training on next states, and overall scoring. What the labels say barely touches either |
| **Not sound for** | Any claim about developers' *intent*, or about kinds of work |
| **Main reason** | The labels are few, and no accepted human check supports them |
| **Reproduce it** | Git tag `de-v2.0-labels-run_0007`; commit and file hashes in [`run.yaml`](run.yaml) |

**Where the labels reach.** The labels enter at two points only: the file identity of a step (notebook 06) and its cut
(notebooks 07 and 08). Everything that uses neither is free of them.

| Part of the data | Depends on the labels? |
|---|---|
| State texts, anchors, targets, weights, window exposures | No |
| Train / validation / test split | Only on *which* developers were set aside for labelling, never on a label |
| Follow-up status (`status_h*`) | Barely: 5 of 37,277 steps. Without any labels, 4 of the 24,623 train windows observed at h = 2 would be lost. Validation and test would not change at all |
| `cut_*`, `segment_*`, `stratum_*`, `rule_stratum_*` | Entirely |

So everything in section 2 limits **results by cut, segment or type**. It does not limit the training set.

## 2. Limits of the `run_0007` labels

1. **There are few of them.**
   - The run labelled 302 steps in 32 windows, from 20 developers.
   - 259 of them fall on steps the detector uses: 42 "yes", 193 "no" and 24 "unclear". The 42 "yes" come from 12
     developers (counted from `cut_features/features.parquet` in the snapshot).
   - That is 0.8 % of the steps the detector then has to judge.
2. **They are one LLM's reading, and repeatable is not the same as right.**
   - A repeat run on the same windows agrees almost fully (κ = 0.89 over three classes). That shows stability only.
   - A blind second reading of 76 steps agrees less (κ = 0.68). It is one reading and not an independent reference, so
     it does not show that the labels are right.
3. **The first check against people was rejected.** Five people were asked to label 60 steps of this same run, and four
   did.
   - They did not agree with each other well enough: alpha 0.365 (95 % interval 0.086 to 0.499). The limit, set before
     labelling, was 0.5.
   - The round therefore **neither confirms nor refutes** the labels.
   - On the 34 steps that people settled, the LLM gave their label on 88 %. Always answering "no" would give it on
     82 %, so this is weak evidence either way.
   - Source: `llm-trajectory-analysis/findings/v3_light_r1.md` on branch `feat/v3-light-r1`, commit `9bfbe52`.
4. **The labelling rules leave five questions open.** Examples are trial-run setup, changed defaults, and steps that mix
   old and new work. A person faces the same doubts, so part of the disagreement is in the question itself.
5. **They may split too much on small edits.** In several audited cases, a one-line rename was called new work. The
   evidence is thin.
6. **They do not mirror the data.** 11 of 19 features differ between labelled steps and the rest. Large files and
   module-level scripts are the least covered.

## 3. Limits of the methods

| Notebook | What is still exploratory or weak | What follows |
|---|---|---|
| 04 | A coarser clock was tested after the data had been seen, and not adopted (protocol DR-04b) | The distinct-state clock stands. At every step size tested, the next step changes about half or more of what a step wrote |
| 06 | Follow-up is judged by a text-similarity threshold of 0.5, a choice with no natural break. One reader audited 30 doubtful steps: 20 were the same file, 4 another file, 6 unclear | The primary policy sets aside too much. 41 % of edits over 100 lines and 23 % of reversals are left unresolved |
| 08 | **The adequacy gate is not passed:** 7 held-out "yes" labels from 5 developers, against 40 from 20. Only the pause before a step was adopted as a predictor | An "intent cut" here means **a pause of at least 13.8 minutes**. Held-out F1 is 0.45, on 32 steps that all come from large files |
| 09 | Five types passed the checks, but so did three and six. The adoption rule counts a finer version of the simple rule as a new typology, and 92 % of segments sit inside one simple stratum | The types are sizes and shapes of work between pauses. They are not tasks, intents or kinds of developer |
| 10 | Follow-up thins out with distance: 95.6 % of anchors are observed at h = 1, and 52.6 % at h = 8 | Different horizons describe different anchors |
| 11 | The similarity between steps of one developer was estimated on a stand-in outcome (ρ = 0.14), before any model was scored | The margins are approximate. Estimate ρ again from real scores on validation |

## 4. How to use this run

**Use it for:**
- training on next states, choosing anchors by `split` and `status_h*`;
- comparing models overall in test (margin ±0.057 for one proportion), and on edits of 2 to 20 lines;
- describing results by type, when they are marked as descriptive and hold under all three cut variants.

**Do not use it for:**
- calling a cut, segment or type an *intent*;
- using `segment_*` or `stratum_*` as a label, a filter, a weight or a model input;
- one persistence figure for edits over 100 lines or for reversals. Report a range: count every unresolved case first as
  lost, then as kept;
- ranking models by type and language in test: 1 of the 12 cells is large enough.

## 5. Open before training

These gates come from the training design (`docs/superpowers/specs/2026-12-18-sft-training-target-design.md` on branch
`feat/fine-tuning`). No re-run of data engineering settles them.

1. **Its stop rule fails on this export** (§5.12). Arm B learns only the edits that survive the next step. Its target is
   the unchanged file on 52 % of training examples, and the rule stops at 25 %.
   - The design sends this back to data engineering. The answer from this side is that no re-run fixes it.
   - Better labels would not help, because the texts stay the same.
   - A coarser clock would help slowly and at a high price. Notebook 04 has a rough proxy: the share of steps whose every
     block is changed again by the next step. It falls from 45 % on the present clock to 25 % only when a step must
     change at least 16 lines, and that keeps 29 % of the anchors. The clock was not adopted (DR-04b).
   - The practical choice is arm B's rule or the limit.
2. **The retention rule (`retention_v1`) awaits its hand-check on DECODE** (§3).
3. **The design still says that training waits for production labels** (§3).

## 6. What new labels would change

| Would change | Would not change |
|---|---|
| The detector, and whether its gate is passed | The texts, anchors, targets and weights |
| Cuts, segments and types | The split, as long as the reserved developers stay the same |
| The test cells by type, and which of them are large enough | The 112 test developers, so most cells would stay thin |
| The version of the export, because its step metadata change | This run: its folder, tag, snapshot and export are never overwritten |

**Where to read more.** The notebooks close with "Conclusions of this run"; the [`findings/`](findings/) give the
evidence; [`protocol.md`](protocol.md) gives the rules.
