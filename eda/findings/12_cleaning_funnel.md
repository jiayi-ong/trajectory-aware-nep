# 12 · The cleaning funnel: findings

Date: 2026-12-13. Notebook: [`notebooks/12_cleaning_funnel.ipynb`](../notebooks/12_cleaning_funnel.ipynb). Tables:
`results/12_cleaning_funnel_*.csv`. Assumptions: `results/12_cleaning_funnel_assumptions.csv`.

**DE 01** is data-engineering notebook 01 (`data_engineering/findings/01_trajectory_units.md`, branch
`feat/jiayi/data-engineering`).

## 1. Question

If every rule that notebooks 02–11 propose is applied together, in one order:
- how much data is left?
- which rule costs the most?
- does any language family, file-size band, developer or stream lose much more than the rest?

This is the adequacy check behind [`consolidated_findings_and_decisions.md`](consolidated_findings_and_decisions.md).

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers** (including DE 01's
  test split).
- **Items.** A stream's items are its snapshots and one acceptance event per group (notebook 10). A resolved y₀
  becomes a **y₀ state**.
- **Rules and thresholds** were fixed before the first run.
  - The **state-forming stages** are, in order:
    1. drop window streams;
    2. drop other snapshots that start mid-line;
    3. drop cut tails and cut heads;
    4. insert y₀ states;
    5. cut sessions at 6.95 h;
    6. collapse exact repeats;
    7. collapse flip-only steps.
  - The **target rules** are: AI step, unresolved acceptance, marked step with no acceptance, capture-flagged step,
    content tie, A-B-A step, merge-created dissimilar step, and flip with a real change.
- **Retention** is the share of raw changed stream transitions whose edit is still a target. **Added targets**, y₀ → N
  steps with only y₀ states before them in their session, are counted apart.
- **Changed after the first run:**
  - The first run divided all targets by the raw changed transitions. That counts additions as retention: the
    "unknown" family reached 1.2, and the median developer 1.04. The first definition is kept as a column, and its
    values are given below. The thresholds did not change.
  - Two tables were added: each rule's cost by size band, and the size of the streams with the most losses.

## 3. Observations

**State-forming stages** (`12_cleaning_funnel_funnel.csv`)

| Stage | Snapshots | y₀ states | States | Sessions ≥ 2 states | Transitions | Change |
|---|---:|---:|---:|---:|---:|---:|
| 0 raw | 37,740 | 0 | 37,740 | 2,783 | 34,194 | — |
| 1 − window streams | 37,411 | 0 | 37,411 | 2,742 | 33,906 | −288 |
| 2 − other mid-line starts | 37,335 | 0 | 37,335 | 2,742 | 33,830 | −76 |
| 3 − cut tails and heads | 36,794 | 0 | 36,794 | 2,742 | 33,289 | −541 |
| 4 + y₀ states | 36,794 | 5,523 | 42,317 | 3,492 | 38,812 | +5,523 |
| 5 session cut | 36,794 | 5,523 | 42,317 | 4,682 | 36,385 | −2,427 |
| 6 collapse repeats | 36,794 | 5,523 | 40,989 | 4,674 | 35,057 | −1,328 |
| 7 collapse flip-only | 36,794 | 5,523 | 40,974 | 4,673 | 35,042 | −15 |

- The y₀ states are 4,616 own, 885 recovered and 22 representative. 59 resolved y₀ are in window streams and are
  not added.
- The 946 dropped snapshots are 2.5 % of all snapshots.

**Target rules** (`12_cleaning_funnel_target_rules.csv`, on the 35,042 final transitions)

| Rule | Marked alone | Only this rule | Removed in order |
|---|---:|---:|---:|
| AI step (into a y₀ state) | 1,985 | 1,907 | 1,985 |
| unresolved acceptance | 97 | 79 | 89 |
| marked, no acceptance | 525 | 492 | 525 |
| capture-flagged | 54 | 48 | 48 |
| content tie | 266 | 235 | 243 |
| A-B-A out or back step | 302 | 186 | 291 |
| merge-created dissimilar | 182 | 72 | 77 |
| flip and real change | 1,087 | 991 | 991 |

- **30,793 targets** remain. 4,849 of them start at a y₀ state, and 3,153 of those are added.
- Two flags mark targets without removing them: kept dissimilar (328) and bridging a dropped snapshot (427).

**Adequacy**

| Stratum | Raw changed transitions | Targets | Added | Retention | First definition |
|---|---:|---:|---:|---:|---:|
| all | 32,840 | 30,793 | 3,153 | **84.2 %** | 93.8 % |
| Python | 24,412 | 22,809 | 2,297 | 84.0 % | 93.4 % |
| JS/TS | 8,393 | 7,942 | 834 | 84.7 % | 94.6 % |
| unknown | 35 | 42 | 22 | 57.1 % | 120 % |
| below 10k chars | 26,662 | 25,779 | 2,744 | 86.4 % | 96.7 % |
| 10k chars or more | 6,178 | 5,014 | 409 | **74.5 %** | 81.2 % |

- Without the window streams, the two size bands keep 86.4 % and 78.1 %.
- **Cost of each rule** (share of raw changed transitions):

  | Rule | All | Below 10k chars | 10k chars or more |
  |---|---:|---:|---:|
  | window streams | 0.9 % | 0.0 % | 4.6 % |
  | other mid-line starts | 0.2 % | 0.1 % | 0.9 % |
  | cut tails and heads | 1.6 % | 1.1 % | 4.1 % |
  | **session cut** | **7.4 %** | 6.8 % | 10.1 % |
  | unresolved acceptance | 0.3 % | 0.3 % | 0.2 % |
  | marked, no acceptance | 1.6 % | 1.8 % | 1.0 % |
  | capture-flagged | 0.2 % | 0.1 % | 0.6 % |
  | content tie | 0.8 % | 0.8 % | 0.7 % |
  | A-B-A | 0.9 % | 0.9 % | 0.9 % |
  | merge-created dissimilar | 0.6 % | 0.5 % | 0.7 % |
  | flip and real change | 3.3 % | 2.9 % | 5.0 % |

  The size-band split was added after the first run.
- **Developers:**
  - 1,100 of 1,141 have a target, against 971 with a raw changed transition. 145 have only added targets.
  - The top developer holds 4.2 % of targets.
  - The median developer keeps 90.3 %.
- **Streams:**
  - The top 10 % of streams by loss hold 63.9 % of losses and 47.6 % of the raw changed transitions.
  - Window streams hold 5.5 % of losses.
  - 233 other streams lose more than half. They have a median of 3 raw changed transitions, 985 in total, and 434
    targets.

**Assumptions**

| ID | Statement | Status | Measured |
|---|---|---|---|
| A12.1 | No single rule removes more than 5 % of the raw changed transitions | fails | 1 / 11 rules: the session cut (7.4 %) |
| A12.2 | Python and JS/TS retention differ by at most 5 points | holds | 0.7 points (first definition: 1.2) |
| A12.3 | Retention of the two size bands differs by at most 5 points | fails | 11.9 points (first definition: 15.5) |
| A12.4 | No stream outside the window streams loses more than half | fails | 233 / 2,733 (first definition: 97) |

## 4. Interpretation

1. **The data is adequate after cleaning.**
   - 84 % of the raw developer steps remain as targets, plus 3,153 added ones.
   - In total there are 30,793 targets in 4,673 sessions, from 1,100 developers.
   - No text is imputed.

   Confidence: high for the counts, given the rules.
2. **No cleaning rule costs more than 3.3 %.** The only rule over the 5 % limit is the session cut. It is DE 01's
   choice of unit, not a data defect: DE 01's own sessions remove 2,230 raw steps (6.5 %), and the rest are steps
   around y₀ states. Confidence: high.
3. **Inserting y₀ resolves many merge points.** Of notebook 08's 312 merge-created dissimilar raw steps, 182
   remain. A merge point is often one group's acceptance: with y₀ in place, the step becomes an AI step followed by
   y₀ → S0, which its own group holds. Confidence: medium. The mechanism fits the counts, but it was not traced step
   by step.
4. **The rules keep the language mix** (A12.2 holds).
5. **The rules under-represent large files** (A12.3 fails). Files of 10k characters or more lose 12 points more:
   - window streams and cut tails, which occur only or mostly in large files;
   - longer pauses;
   - more redaction flips.

   The shift is moderate: large files hold 18.8 % of raw changed steps and 16.7 % of kept targets. Confidence: high.
6. **Losses are spread over many small streams, not held by a few bad ones** (A12.4 fails, but for small streams).
   Dropping the 233 streams that lose most would lose 434 more targets and gain nothing, because their bad
   transitions are already excluded one by one. Confidence: high.

## 5. Implications for data engineering

- **Proceed with the decisions in the consolidated document.** Together they keep 84 % of raw developer steps.
- **Flag and exclude transitions; do not drop streams.** The only exception is the 41 window streams.
- **Report every result by size band** (below or at least 10k characters), and with and without window streams.
  Large files are under-represented among targets.
- **Keep the session cut** (DE 01). If cross-session steps are wanted later, they can be a separate kind of target:
  they are 7.4 % of raw changed transitions.
- **Keep added targets** (y₀ → N with only y₀ states before it in its session). They are real developer edits after an acceptance.
  They give data to 145 developers who have none otherwise.
- **Open question for the researcher:** whether 12 points less retention in large files matters for the study's
  claims. If it does, the window streams could be kept and diffed only over the lines both windows cover (notebook
  07). That is more work.
