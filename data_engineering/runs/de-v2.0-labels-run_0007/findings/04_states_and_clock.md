# 04 · States and the observation clock: findings

Date: 2026-12-14; the test of a coarser clock is dated 2026-12-18. Notebook:
[`notebooks/04_states_and_clock.ipynb`](../notebooks/04_states_and_clock.ipynb). Tables:
`results/04_states_and_clock_*.csv`. Code: `src/nep_data/states.py`, `src/nep_data/construction_audit.py` and
`src/nep_data/edits.py`, tested in `tests/unit/data_engineering/test_data_states.py` and `test_data_edits.py`. Rules:
[`protocol.md`](../protocol.md) §2 (T, R, the construction audit), DR-04 and DR-04b.

## 1. Question

Does the distinct-state clock remove the recorder's repeat captures without removing anything else?
- Which targets does it remove, and does the removal fall evenly across languages, file sizes, splits, edit sizes
  and reversals?
- Do label keys, A → B → A returns and anchor balance survive the collapse?
- How many steps change only presentation, by the token rule and by the EDA's whitespace rule?
- How are sessions distributed, and how much do they depend on the gap valley?
- Would a coarser clock make a step a unit of work? A work clock keeps a distinct state once it differs from the
  last kept state by at least L lines. Does the next step then change less of what a step wrote?

**Why it matters.** The prediction target is defined on this clock ([`docs/data-engineering.md`](../../../../docs/data-engineering.md)
§12). A repeat capture read as a target is a "no-edit" step that the recorder made. Recording frequency differs by
developer, so it would also weight developers unevenly. If the recorder often cut inside an edit, the next step would
finish or fix what a step had just written. The training-target design found on the pilot export that most
next-step blocks are changed again by the state after, so the clock's granularity is tested here.

## 2. Data read

- **Clean streams** of notebook 01:
  - 3,265 streams, 41,834 states and 38,570 steps;
  - 1,293 of the steps are unchanged, that is, repeat captures.
- **The split** of notebook 03.
- **Settings read from notebook 01:**
  - the gap valley, 25,740 s;
  - the redaction tags.
- **New settings:**
  - the valley's smoothing range (21,960–29,196 s), used as a sensitivity;
  - for the coarser clock, set in advance in DR-04b: the grid L ∈ {1, 2, 4, …, 128}, the knee gain 0.025, the
    anchor guard of one half, and 1,000 developer-cluster bootstrap replicates (seed 20261218).
- **The coarser clock is measured on train only:** 29,005 distinct steps of 905 developers.

## 3. Observations

**The collapse is exact and lossless.**
- **States.** 41,834 clean states become 40,541 distinct states, in 1,291 runs of repeats: 1,289 of two captures
  and 2 of three.
- **Steps.** The 37,277 distinct steps are exactly the changed clean steps, with the same keys (asserted).
- **Returns.** All 125 exact returns survive, as do all 293 A-B-A steps out (asserted).
- **Short streams.** No stream drops below two states. The 52 streams with one state had one from the start.

**The removal falls on bin 0 only, and almost evenly across groups:**

| Grouping | Group | Targets before | After | Retained |
|---|---|---:|---:|---:|
| family | js_ts | 9,864 | 9,465 | 96.0 % |
| family | python | 28,650 | 27,756 | 96.9 % |
| family | unknown | 56 | 56 | 100 % |
| size band | < 10k chars | 32,273 | 31,071 | 96.3 % |
| size band | ≥ 10k chars | 6,297 | 6,206 | 98.6 % |
| split | train | 29,938 | 29,005 | 96.9 % |
| split | validation | 4,199 | 4,076 | 97.1 % |
| split | test | 4,433 | 4,196 | 94.7 % |
| reversal | yes | 2,857 | 2,661 | 93.1 % |
| size bin | 0 lines | 1,293 | 0 | 0 % |
| size bin | 1 line and above | 37,277 | 37,277 | 100 % |

- **Test.** Test keeps the least. One test developer holds 49 % of test's repeats.
- **Reversals.** The 196 reversal targets removed are repeat captures inside A-B-A excursions, not returns.
- **Anchors.** Their concentration barely changes. The top developer holds 4.9 % before and 4.5 % after; the top
  ten hold 20.1 % and 19.2 %.

**Targets are mostly small, and time between them is heavy-tailed.**
- **Line work.** The median is 5 lines and the 90th percentile 62.
- **Size bins:**
  - 1 line: 2.6 %;
  - 2–5 lines: 49.9 %;
  - 6–20 lines: 27.8 %;
  - 21–100 lines: 12.3 %;
  - more than 100 lines: 7.4 %.
- **Elapsed time.** The median is 49 s, the 90th percentile 56 min, and the 99th percentile about 14 days.

**Few steps change only presentation, and the two rules disagree on where.**

| Class | Steps | Also whitespace-only to the EDA |
|---|---:|---:|
| tokens_equal | 1,054 (2.8 %) | 1,054 |
| comment_only | 717 (1.9 %) | 13 |
| content | 35,450 | 271 |
| no grammar (unknown) | 56 | 5 |

The 271 content steps that are whitespace-only to the EDA divide as follows:
- 244 are Python steps whose indentation change alters the syntax tree;
- 27 are JS/TS steps that change whitespace inside strings or templates.

**Sessions barely depend on the threshold.**
- 2,408 distinct steps (6.5 %) start a new session at 7.15 h.
- Streams with two or more sessions number 1,052, 1,036 and 1,027 at 6.10, 7.15 and 8.11 h.

**A coarser clock does not make the next step keep more of a step** (train; `results/04_states_and_clock_work_clock.csv`).

| L | Anchors kept | Work step, median lines | Rework r(L) [95 % CI] | Gain Δ(L) = r(L) − r(2L), paired [95 % CI] | Blocks touched | Steps with every block touched |
|---:|---:|---:|---|---|---:|---:|
| 1 | 100 % | 5 | 0.553 [0.539, 0.568] | −0.001 [−0.004, 0.003] | 0.50 | 0.45 |
| 2 | 97 % | 5 | 0.556 [0.542, 0.573] | 0.044 [0.034, 0.054] | 0.50 | 0.45 |
| 4 | 70 % | 8 | 0.495 [0.480, 0.511] | 0.002 [−0.008, 0.012] | 0.50 | 0.35 |
| 8 | 45 % | 17 | 0.479 [0.462, 0.499] | −0.025 [−0.035, −0.015] | 0.51 | 0.28 |
| 16 | 29 % | 36 | 0.498 [0.477, 0.519] | −0.048 [−0.062, −0.035] | 0.54 | 0.25 |
| 32 | 19 % | 75 | 0.543 [0.518, 0.567] | −0.043 [−0.059, −0.026] | 0.58 | 0.22 |
| 64 | 12 % | 135 | 0.597 [0.571, 0.624] | −0.048 [−0.066, −0.030] | 0.63 | 0.23 |
| 128 | 7 % | 224 | 0.662 [0.631, 0.692] | | 0.69 | 0.23 |

- **Rework** is the share of a step's lines that the next step deletes or replaces, averaged per developer, then over
  developers. **Blocks touched** is the pooled share of a step's blocks of which the next step changes any line.
- **The rule adopts L = 1.** Δ(1) ≤ 0.025, so DR-04b's knee is at the first grid point.
- **The first comparison is nearly empty.** L = 2 merges only one-line steps, 2.6 % of distinct steps. From L = 2,
  the knee would be L = 4.
- **Rework does not fall like c/L.** It falls from L = 2 to L = 8, then rises. The fit r∞ + c/L gives c = −0.017,
  with residuals that fall, then rise.
- **Steps with every block touched** fall with L, and level off near 0.23 from L = 32. The share of blocks touched
  does not fall.
- **The cost.** L = 4 hides 87 % of exact returns and leaves a tail of 827 states in 559 streams. L = 8 keeps 761
  of 905 developers. Files of 10k characters or more keep more of their anchors at every L (79 % against 68 % at
  L = 4).

## 4. Interpretation

1. **Repeat captures are a small, recorder-made share of targets.** Confidence high: the collapse is asserted to
   remove nothing but repeats.
   - They are 3.4 % of raw-capture targets.
   - They concentrate in some developers: one test developer holds half of test's repeats.
   - Under the raw-capture policy, that developer's anchors would carry many "no-edit" targets. The distinct
     clock removes this recorder effect.
2. **The collapse does not bias the construction by language, size or split.** Retention is 95–99 % in every group,
   and the removed targets are all of size 0. Confidence high.
3. **"Whitespace-only" is not "presentation-only" in Python.** An indentation change moves a statement into or out
   of a block, which changes what the code does. The token rule sees this and the EDA's whitespace rule does not.
   Confidence high: the mechanism follows from Python's grammar.
4. **Session boundaries are a stable descriptive attribute.** Confidence high for stability. What a session means
   for developer behaviour is not tested here.
5. **Step size is not what makes the next step change a step.** Half or more of a step's lines and blocks are
   changed again by the next step at every L (0.48–0.66 of lines, 0.50–0.69 of blocks), from steps of a median 5
   lines to steps of 224.
   - The rework the training-target design found is then mostly not a product of where the recorder cut.
     Confidence medium:
     - the measure is a line diff and cannot tell a finished line from a half-typed one;
     - larger next steps change more lines, which may hide a fall in boundary rework at large L.
   - **Why fewer steps have every block touched at larger L.** Larger steps hold more blocks, so it is less likely
     that all are touched. Each block's chance of being kept does not rise. Confidence high: the share of blocks
     touched stays near 0.50.
   - **The knee rule's premise, rework ≈ r∞ + c/L, does not hold.** A knee at L = 4 would buy 4 points of rework for
     30 % of anchors and 87 % of exact returns. Confidence high for the observation.

## 5. Implications

1. **Use the distinct-state clock everywhere downstream.**
   - Anchors are distinct states, targets are next distinct states, and horizons count distinct steps.
   - Raw-capture counts stay available as `multiplicity` and `target_captures`.
2. **Do not treat whitespace-only Python steps as no-edit targets.**
   - If the evaluation's diff policy needs a presentation-only class, use `presentation == "tokens_equal"`.
   - `comment_only` is a separate decision: comments are content under the token rule.
3. **Report results by target-size bin.**
   - Half of all targets change 2–5 lines, and 7 % change more than 100.
   - A metric averaged over anchors is mostly a statement about small edits.
4. **Keep sessions as an attribute.** They describe when work paused, and never end follow-up (protocol §1).
5. **Keep the distinct-state clock** (DR-04b).
   - A training label that keeps only the blocks a later state keeps exactly will lose half or more of a step's
     blocks on this data, at any step size.
   - Whether that suits a training target is a question about the label's rule, not about the clock.
