# 09 · Returns: findings

Date: 2026-12-19. Notebook: [`notebooks/09_returns.ipynb`](../notebooks/09_returns.ipynb). Tables:
`results/09_returns_*.csv`. Assumptions: `results/09_returns_assumptions.csv`.

Lead 7 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). Tagging rollbacks with a near-return margin,
and a "return present" stratum, are leads from the exploratory data engineering.

## 1. Question

When a state moves back towards an earlier state (a return), what happened? A capture defect being undone, a return
from another text, a return after a long pause, a quick self-correction, or something else?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), notebook 03's shared-snapshot streams, **all
  developers**; no split is applied.
- Identical consecutive snapshots are collapsed into **states**: 36,386 from 37,740 snapshots.
- **Near-return margin:** $m_t = \max_{j<t-1}\text{sim}(S_t,S_j) - \text{sim}(S_t,S_{t-1})$, with sim =
  `rapidfuzz.fuzz.ratio / 100`, over whole streams. A return is **clear** when $m_t >$ `CLEAR_MARGIN`.
- Settings, in the parameters cell committed before the run, each with a sensitivity row:
  - `CLEAR_MARGIN` = 0.05, a reference value (also 0.02 and 0.10);
  - `LOW_SIM` = 0.5, a reference value (notebook 08 reports 0.4 and 0.6);
  - `LONG_PAUSE_S` = 7.15 h, notebook 03's gap valley at Scott's bandwidth (also 6.10 and 8.11 h, the valley at the
    other bandwidths);
  - `QUICK_S` = 120 s (also 60 and 300 s);
  - capture flags from notebook 07, with its settings; the shape of the return step by `change_shape` (containment
    0.8).
- The redaction part of lead 7 is out of scope.

## 3. Observations

- 30,066 states have a margin. 7,896 (26.3 %) are positive and **2,630 (8.7 %) are clear returns.**
- **Only 55 states return exactly to an earlier text, and only 5 clear returns are exact.**
- **No gap in the margins separates returns from other states.** The counts fall steeply, from 3,766 margins between 0
  and 0.01 to 234 between 0.04 and 0.05, and slowly from there.

**Classes of clear returns** (first that fits)

| Class | Rule | Clear returns | Share |
|---|---|---:|---:|
| 1 capture fault | the return step is capture-flagged, or the excursion is one state and its step out is | 575 | 21.9 % |
| 2a back from a dissimilar text: a block undone | return step below 0.5 similarity, shape deletion or insertion | 225 | 8.6 % |
| 2b back from a dissimilar text: other text | return step below 0.5 similarity, shape "other" | 595 | 22.6 % |
| 3 across a long pause | the excursion contains a pause of at least 7.15 h | 451 | 17.1 % |
| 4 quick self-correction | a one-state excursion undone within 120 s | 93 | 3.5 % |
| 5 unexplained | none of the above | 691 | 26.3 % |

**Sensitivity**

| Setting | Values | Effect |
|---|---|---|
| `CLEAR_MARGIN` | 0.02 / 0.05 / 0.10 | 3,552 / 2,630 / 1,897 clear returns; class 1 at 20–22 %; class 5 from 31.7 % to 23.2 %; class 2 from 25.6 % to 37.7 % |
| `LONG_PAUSE_S` | 6.10 / 7.15 / 8.11 h | class 3: 459 / 451 / 448 |
| `QUICK_S` | 60 / 120 / 300 s | class 4: 45 / 93 / 157 |

**By time scale and family**
- Capture faults come mostly within 10 minutes of the target (417 of 575); returns from other text most often after
  7.15 h or more (257 of 595); unexplained returns within an hour (639 of 691).
- Of the 812 returns after a one-state excursion, 229 are capture faults.
- Python has 92.2 clear returns per 1,000 states and JS/TS 73.5. Per 1,000 states, Python's excess is in capture
  faults (21.8 against 11.5) and returns from a dissimilar text (30.5 against 17.6); unexplained returns are about
  22 per 1,000 states in both.

## 4. Interpretation

1. **Clear returns mix at least five kinds of event**, and a margin alone cannot tell them apart. Lead 7 is
   confirmed. Confidence: high for the mix; the split moves by a few points with the margin and does not depend on
   the pause. How many returns are clear is set by `CLEAR_MARGIN`: the value sits where the fall of the counts levels
   off, not at a break.
2. **About a fifth of clear returns undo a capture defect** (notebook 07): a window move or truncation changes much of
   the file, and the next good capture "returns". Confidence: high.
3. **About 31 % come back from a dissimilar text.** Nearly three quarters of these replace most of the text, which fits the
   A-B-A excursions to another text of notebook 08; the rest put back a removed or added block. Confidence: medium.
4. **The unexplained quarter is not a count of design reverts.** Reverts can also fall in classes 2a and 3, and class
   5 holds other edits too; only reading the code would separate them. Confidence: high for this limit.
5. **Quick self-correction is rare** under a one-state rule, and its count depends on `QUICK_S`. run_0001's audit
   found 4 of 17; it may have read multi-state self-corrections that this rule puts in class 5. Confidence: medium.
6. **A return is almost never an exact restoration** (5 of 2,630). The margin measures "closer to an older state",
   not "back to it". Confidence: high.

## 5. Implications

- **For returns (DE):** a rollback tag or "return present" stratum built on the margin mixes these classes. The EDA
  reports the class of each clear return; which classes count as a rollback is DE's choice.
- **For capture defects:** class 1 returns end at, or step around, a snapshot that notebook 07's rules flag, and
  notebook 12 drops those snapshots. Returns are not recounted after the drops.
- **For sessions (DE):** class 3 (451) are returns that span notebook 03's gap valley; a margin within sessions
  would not see them.
- **Report return rates by family only by class.** The raw Python excess is capture and interleaving.
- **Open question for the researcher:** should quick multi-state self-corrections be their own class? That needs a
  rule fixed before looking, for example an excursion of at most k states within t seconds, with sensitivity shown.
