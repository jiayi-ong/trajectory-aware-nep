# 09 · Returns: findings

Date: 2026-12-11. Notebook: [`notebooks/09_returns.ipynb`](../notebooks/09_returns.ipynb). Tables:
`results/09_returns_*.csv`. Assumptions: `results/09_returns_assumptions.csv`.

Lead 7 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). **DE 04/06/07** are data-engineering notebooks
04, 06 and 07 (branch `feat/jiayi/data-engineering`).

## 1. Question

When a snapshot moves back towards an earlier state (a return), what happened? Is it a design revert, a quick
self-correction, a switch back from another file, or a capture artefact?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all streams, **all developers** (including DE 01's test
  split).
- Identical consecutive snapshots are collapsed into **states**: 36,386 from 37,740 snapshots.
- **Near-return margin:** $m_t = \max_{j<t-1}\text{sim}(S_t,S_j) - \text{sim}(S_t,S_{t-1})$, with sim = `fuzz.ratio / 100`.
  A return is **clear** when $m_t >$ `CLEAR_MARGIN` = 0.05 (DE 07's value).
- **Differences from DE 04:** the margin runs over whole streams, not within sessions, and it collapses only
  identical texts, not reformatting-only steps.
- Settings fixed before the run:
  - `LOW_SIM` = 0.5;
  - `LONG_PAUSE_S` = 6.95 h (DE 01's session cut);
  - `QUICK_S` = 120 s, with 60 s and 300 s shown for sensitivity;
  - capture flags from notebook 07 (`nep_eda.capture`).
- The redaction part of lead 7 is out of scope.

## 3. Observations

- 30,066 states have a margin. 7,896 (26.3 %) are positive and **2,630 (8.7 %) are clear returns.**
- **Only 55 states return exactly to an earlier text, and only 5 clear returns are exact.**

**Classes of clear returns** (first that fits)

| Class | Rule | Clear returns | Share |
|---|---|---:|---:|
| 1 capture fault | the step out of the target, or the return step, crosses a moved window or touches a cut tail | 701 | 26.7 % |
| 2 back from a dissimilar text | the return step's similarity is below 0.5 | 707 | 26.9 % |
| 3 across a long pause | the excursion contains a pause of at least 6.95 h | 446 | 17.0 % |
| 4 quick self-correction | a one-state excursion undone within 120 s | 86 (44 at 60 s, 142 at 300 s) | 3.3 % |
| 5 other | none of the above | 690 | 26.2 % |

**By time scale**
- Within a minute, capture faults lead (238 of 630).
- Across 6.95 h or more, every return is class 1, 2 or 3; none is "other".
- One-state excursions are mostly capture faults (314 of 812).

**By family.** Python has 92.2 clear returns per 1,000 states and JS/TS 73.5. The excess is in capture faults (610
against 89) and dissimilar texts (580 against 127).

## 4. Interpretation

1. **Clear returns are a mix of events, and design reverts are at most a quarter of them.** Lead 7 is confirmed.
   Confidence: high for the mix. Class 5 is an upper bound on reverts: it also holds deleting and retyping and
   scaffolding removal, which only reading can separate.
2. **A quarter of clear returns are phantom returns** made by cut tails and moved windows (notebook 07). A capture
   defect changes much of the file, and the next good capture "returns". Confidence: high.
3. **Another quarter are excursions to a very different text and back**, the A-B-A pattern of notebook 08, most
   likely sibling files. Confidence: medium-high.
4. **Quick self-correction is rare** under a strict one-state rule (2–5 %). run_0001's audit found 4 of 17. The
   difference may be that the audit read multi-state self-corrections that this rule puts in class 5. Confidence:
   medium.
5. **A return is almost never an exact restoration** (5 of 2,630). The margin measures "closer to an older state",
   not "back to it". Confidence: high.

## 5. Implications for data engineering

- **Before tagging rollbacks with the margin (DE 04) or building a "return present" stratum (DE 06), remove:**
  - returns whose step out or back is capture-flagged (class 1);
  - returns from a dissimilar text (class 2), with notebook 08's A-B-A flag.

  DE 04's within-session margin already avoids class 3. Classes 1 and 2 remain in DE's version and make up about
  half of clear returns here.
- **DE 07's thinning, which keeps clear returns, would keep capture artefacts.** Apply notebook 07's flags first.
- **If "rollback" is a modelled event,** define it as class 5 within a session, and validate it on a labelled sample.
  Do not use the raw margin alone.
- **Report return rates by family only after removing classes 1–2.** The raw Python excess is a capture and
  interleaving effect.
- **Open question for the researcher:** should quick multi-state self-corrections be their own class? That needs a
  rule fixed before looking, for example an excursion of at most k states within t seconds, with sensitivity shown.
