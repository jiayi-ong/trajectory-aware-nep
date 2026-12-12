# 11 · Scorecard

## Question

Across all ten properties, where can each metric be trusted, and which changes to the metric set do the assessments support?

## Data

- The `summary.csv` of notebooks 00–10.
- Per (metric, property): the notebook's `overall` verdict, or else the worst verdict among its checks.
- Outputs: `results/11_scorecard/scorecard.csv` (verdicts), `issues.csv` (the reason behind every warn and fail) and `all_checks.csv` (every row).

## Observations

- **Simulator checks (P0):** all pass.
- **P1 (definitions):** every metric passes.
- **One fail remains:** durability under P3. On the examples scored at both doses, its value is unchanged; the fail comes from the population changing with recall (notebook 03, follow-up).
- **Two single-dataset fails were re-tested across 20 draws, and their bias was within the margin** (notebooks 05 and 06):
  - FIR and unnecessary lines under random missingness;
  - survival at B = 20 under random truncation.
- **One fail in the first run was a test error, now corrected:** Future@W's monotonicity, where the common support was mis-specified (notebook 06).

**Warns per metric:**

| Warns | Metrics |
|---|---|
| 0 | coverage |
| 1 | EM |
| 2 | location F1, work reduction, worsening rate, LeadLines (two more properties are info) |
| 3 | Jaccard, joint F1, content F1, unnecessary lines, ExactWithin, terminal F1 |
| 4 | FIR, stable F1, survival, durability (plus its fail) |
| 5 | Future@W, lead, rollback, line burden |

**Warns by property:**

- **P5:** the most common, 15 metrics. These are the harm metrics, gameable by doing nothing, and all valid-population metrics, inflated by informative missingness.
- **P10:** 16 metrics, all on the generic policy grid.
- **P6 and P7:** most temporal metrics. The exceptions are stable F1 in P6, and terminal F1 and survival in P7.
- **P9:**
  - power: FIR, unnecessary lines, rollback;
  - coverage: joint F1, content F1, rollback.
- **P4:** Jaccard (unchanged code), survival and LeadLines (the work clock counts unrelated edits).
- **P2:** FIR, stable F1, Future@W, terminal F1, survival, rollback, all from the criterion correlation.

**Not assessed (n/a):**

- coverage in P2–P4 and P6–P9;
- LeadLines in P2, P3, P6 and P9;
- survival in P9;
- the immediate metrics in P6–P8, where they do not apply.

## Interpretation and implications

The scorecard does not crown single metrics. It says **under which conditions** each metric can be trusted. Read with the findings files, it suggests the following. This is a proposal for the research team, conditional on the simulator, and not a decision.

**Immediate alignment**

- **Joint edit F1** as primary, with **location and content F1** as its diagnostic decomposition. They are redundant in rank (P10) but explain the kind of miss (P2, P3).
- **EM** as the strict view.
- **Line Jaccard** only as a negative control: scaffold-dominated (P4) and range-compressed (P3).

**Cost and harm** (always next to a benefit metric, P5)

- **FIR**, with unnecessary lines as its magnitude. Both are underpowered at 114 developers (P9).
- **Work reduction and worsening rate** together. They separate on construct contrasts (P10).

**Reliability**

- **Coverage**, always reported. It is the only signal of informative missingness, which inflates every valid-population metric (P5).

**Future alignment and retention** (each with its support, P6, compared on common support, P3)

- **Stable F1**, preferably with k = 3 when capture density varies (P7).
- **Future@W or terminal F1**, not both (P10).
- **ExactWithin.**
- **Durability.** It is conditional, so compare it on common support (P3, P6).
- **Lead or line burden**, not both (P10). Line burden carries the cost side.
- **Rollback or survival**, not both (P10). Survival's whole-file work clock is distorted by unrelated edits (P4), and Kaplan–Meier is biased by realistic truncation (P6). Until a local work clock exists, rollback is the simpler, assumption-light choice. It is underpowered (P9) and must be reported with its entry count.
- **LeadLines** only as a description of when anticipation pays off. It is not a ranking metric (P10), and it is capture-dependent despite its work-clock unit (P7).

**Most important changes to consider**

1. A **local work clock** for survival and LeadLines: changed lines near the block, not in the whole file.
2. **Common-support comparisons** for every conditional metric.
3. **Coverage-aware reporting**: scheduled-population variants next to valid-population ones.
4. **BCa or studentized cluster intervals** at about 114 developers.

Every verdict rests on the simulator's generative model (notebook 00). The effects found here should be confirmed on DECODE, starting with:

- hand-labelled retention on code with moves and repeated lines (P8);
- whether session ends are related to rollbacks (P6).
