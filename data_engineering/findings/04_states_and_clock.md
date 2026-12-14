# 04 · States and the observation clock: findings

Date: 2026-12-14. Notebook: [`notebooks/04_states_and_clock.ipynb`](../notebooks/04_states_and_clock.ipynb).
Tables: `results/04_states_and_clock_*.csv`. Code: `src/nep_data/states.py` and `src/nep_data/construction_audit.py`,
tested in `tests/unit/data_engineering/test_data_states.py`. Rules: [`protocol.md`](../protocol.md) §2 (T, R, the
construction audit) and DR-04.

## 1. Question

Does the distinct-state clock remove the recorder's repeat captures without removing anything else?
- Which targets does it remove, and does the removal fall evenly across languages, file sizes, splits, edit sizes
  and reversals?
- Do label keys, A → B → A returns and anchor balance survive the collapse?
- How many steps change only presentation, by the token rule and by the EDA's whitespace rule?
- How are sessions distributed, and how much do they depend on the gap valley?

**Why it matters.** The prediction target is defined on this clock ([`docs/data-engineering.md`](../../docs/data-engineering.md)
§12). A repeat capture read as a target is a "no-edit" step that the recorder made. Recording frequency differs by
developer, so it would also weight developers unevenly.

## 2. Data read

- **Clean streams** of notebook 01:
  - 3,265 streams, 41,834 states and 38,570 steps;
  - 1,293 of the steps are unchanged, that is, repeat captures.
- **The split** of notebook 03.
- **Settings read from notebook 01:**
  - the gap valley, 25,740 s;
  - the redaction tags.
- **The only new setting** is the valley's smoothing range (21,960–29,196 s), used as a sensitivity.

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
