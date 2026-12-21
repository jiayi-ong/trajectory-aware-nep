# 11 · Scorecard

## Question

Across all ten properties, where can each metric be trusted, and which changes to the metric set do the assessments support?

## Data

- The `summary.csv` of notebooks 00–10.
- Per (metric, property): the notebook's `overall` verdict, or else the worst verdict among its checks.
- Outputs: `results/11_scorecard/scorecard.csv` (verdicts), `issues.csv` (the reason behind every warn and fail) and `all_checks.csv` (every row).
- No multiplicity correction: a metric meets 10 to 30 checks, so a few warns are expected by chance alone.

## Observations

- **Simulator checks (P0):** all pass.
- **P1 (definitions) and P2 (construct validity):** every metric passes.
- **One fail:** durability under P3. On the examples scored at both doses, its value is unchanged; the fail comes from the population changing with recall (notebook 03, follow-up).
- **P10:** every metric with a declared direction passes. On the declared contrast, immediate metrics prefer the model that also predicts soon-undone edits, and persistence metrics prefer the one that does not. ExactWithin and LeadLines carry no expectation (info).

**Warns per metric:**

| Warns | Metrics |
|---|---|
| 0 | EM, coverage |
| 1 | location F1, work reduction, worsening rate, terminal F1, LeadLines |
| 2 | Jaccard, joint F1, content F1, FIR, unnecessary lines, stable F1, ExactWithin |
| 3 | Future@W, survival, durability (plus its fail) |
| 4 | lead, rollback, line burden |

**Warns by property:**

- **P5**, 14 metrics: the harm metrics are gameable by doing nothing, and every valid-population metric except survival, rollback and LeadLines is inflated by informative missingness.
- **P6**, 7 metrics: Future@W and ExactWithin (support), and the five conditional metrics (the conditional trap). Durability, survival, rollback and line burden also shift when traces end because an edit was abandoned.
- **P7**, 7 metrics: the temporal metrics that depend on capture density. Terminal F1 and survival pass.
- **P9**, 5 metrics: interval coverage (joint F1, content F1), power (FIR, unnecessary lines), both (rollback).
- **P3**: lead, survival, rollback and line burden (inconclusive under recall), as well as durability's fail.
- **P4**: Jaccard (unchanged code), survival and LeadLines (the work clock counts unrelated edits).

**Not assessed (n/a):**

- coverage in P2–P4 and P6–P9;
- LeadLines in P2, P3, P6 and P9;
- survival in P9;
- the immediate metrics in P6–P8, where they do not apply.

## Interpretation and implications

The scorecard does not crown single metrics. It says **under which conditions** each metric can be trusted. Read with the findings files, it suggests the following. This is a proposal for the research team, conditional on the simulator, and not a decision. The set chosen for the first report is in [`decisions/2026-12-20-report-metric-set.md`](../decisions/2026-12-20-report-metric-set.md).

**The research question.** Notebook 10 shows the mechanism by which measuring persistence can change how models compare. A model that also predicts the edits a developer soon undoes wins every immediate metric and loses every persistence metric. Models that differ only in how many lasting edits they predict are ranked alike by all metrics. How much this matters on real data depends on how much churn DECODE has, which is the first thing to measure there.

**Immediate alignment**

- **Joint edit F1** as primary, with **location and content F1** as its diagnostic decomposition. They explain the kind of miss (P2, P3).
- **EM** as the strict view.
- **Line Jaccard** only as a negative control: scaffold-dominated (P4) and range-compressed (P3).

**Cost and harm** (always next to a benefit metric, P5)

- **FIR**, with unnecessary lines as its magnitude. Both are underpowered at 114 developers (P9).
- **Work reduction**, with worsening rate as its harm side. They rank models almost alike (P10, ρ = 0.98), so worsening rate is optional.

**Reliability**

- **Coverage**, always reported. It is the only signal of informative missingness, which inflates almost every valid-population metric (P5).

**Persistence and future alignment** (each with its support, P6; conditional ones compared on common support, P3)

- **Stable F1**, preferably with k = 3 when capture density varies (P7). It departs from joint edit F1 only when models differ in predicting soon-undone edits (P10), and it is not conditional.
- **Durability**, on common support. It is the retention metric least affected by how traces end (P6).
- **Future@W**, to credit anticipation. Immediate metrics penalise anticipation (P3).
- **Line burden or lead**, not both: they rank models almost identically (P10). Line burden also carries the cost of proposals that never appear.
- **Survival or rollback**, at most one, and only after checking how traces end. They rank models almost identically (P10). Both are strongly biased when traces end because an edit was abandoned (P6). Survival's whole-file work clock also counts unrelated edits (P4), and rollback is underpowered (P9).
- **Terminal F1** is optional: its design effect is high (P9), and it depends on how far an example is from the end of the trace.
- **ExactWithin** behaves like an immediate metric: it reverses joint edit F1 on 1% of model pairs, and prefers the model that predicts soon-undone edits (P10). It is a timing-tolerant strict view, not a persistence metric.
- **LeadLines** only as a description of when anticipation pays off. It is capture-dependent despite its work-clock unit (P7).

**Most important changes to consider**

1. **Common-support comparisons**, with the support reported, for every conditional metric: durability, lead, survival, rollback and line burden.
2. **Coverage-aware reporting**: scheduled-population variants next to valid-population ones.
3. **A check of how traces end** before survival or rollback is used to compare models.
4. A **local work clock** for survival and LeadLines: changed lines near the block, not in the whole file.
5. **96% intervals**, or caution with differences whose 95% interval only just excludes 0, at about 114 developers (P9).

Every verdict rests on the simulator's generative model (notebook 00 and `docs/simulation.md`). The effects found here should be confirmed on DECODE, starting with:

- the share of next-step edits that developers undo within two snapshots (P10);
- whether trace ends are more common right after a rollback (P6);
- hand-labelled retention on code with moves and repeated lines (P8).
