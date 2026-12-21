# 10 · P10 Does measuring persistence change how models compare?

## Question

Can each metric rank two models differently from joint edit F1, the immediate next-edit metric? When it does, is the reason the behaviour it claims to measure? Which metrics rank models almost identically?

## Data

- 18 simulated models, crossing three settings:
  - lasting recall (0.4, 0.7, 1.0): the share of next-step edits that last which the model predicts;
  - transient recall (0, 0.5, 1.0): the share of next-step edits that the developer undoes within two snapshots which the model also predicts;
  - anticipation (0, 0.5): the share of lasting edits made 2 or 3 snapshots later which the model predicts now.
- Every model also invents 0.5 edits per example, with the same draws for all.
- `exploratory_churn` (reference, 20% of next-step edits soon undone) and `stable_build` (6%), 114 developers each.
- Paired cluster bootstrap with 500 replicates; all models share their random draws.
- The expected directions of the declared contrast were written with the results of notebooks 02–09 in view.

## Observations

- **Declared contrast**, the chaser (`L1.0-T1.0-F0.0`) against the lasting-only model (`L1.0-T0.0-F0.0`), on `exploratory_churn`. All 18 declared directions hold:

  | Metric | Δ (chaser − lasting only) | Better model |
  |---|---|---|
  | joint edit F1 | +0.100 (0.091, 0.107) | chaser |
  | EM | +0.136 | chaser |
  | work reduction | +0.187 | chaser |
  | stable F1 | −0.079 (−0.086, −0.072) | lasting only |
  | lead | −0.100 | lasting only |
  | durability | −0.043 | lasting only |
  | survival S(10) | −0.202 | lasting only |
  | rollback | +0.197 (lower is better) | lasting only |
  | line burden | +0.072 (lower is better) | lasting only |
  | Future@W | −0.015 | lasting only |
  | terminal F1 | −0.006 | lasting only |
- **On `stable_build`** the pattern is the same but smaller (edit F1 +0.027, stable F1 −0.020, survival −0.069). Future@W (+0.007) and terminal F1 (+0.001) prefer the chaser there; this is not explained.
- **Reversals of joint edit F1** across the 150 model pairs it separates (`exploratory_churn`):
  - immediate metrics: 0–9%;
  - persistence and future metrics: line burden 49%, lead 49%, rollback 45%, survival 43%, terminal F1 41%, Future@W 34%, durability 21%, stable F1 17%;
  - ExactWithin 1%.
- **Causes**, on pairs that differ in one setting only:
  - only lasting recall: no metric reverses edit F1, except rollback on 2 of 18 pairs;
  - only transient recall: every persistence and future metric reverses it on 78–100% of pairs, and no immediate metric does. On `stable_build`, Future@W and terminal F1 never do;
  - only anticipation: Future@W, terminal F1, lead and line burden reverse it on every pair, durability on a third to a half. Stable F1, survival and rollback never do.
- **Near-duplicates** (|ρ| ≥ 0.9 in both scenarios): the immediate metrics with each other and with work reduction and worsening rate; survival and rollback (ρ ≈ 1.00); lead, line burden and terminal F1 (0.94–0.999). Stable F1, durability, Future@W and ExactWithin have none.

## Interpretation

- In this simulation, measuring persistence changes how models compare, and for the reason it should. Persistence metrics depart from edit F1 when models differ in chasing soon-undone edits or in anticipating later ones, and agree with it when models differ only in how many lasting edits they predict.
- The size of the effect depends on churn: the chaser's edit-F1 advantage is 0.100 at 20% churn and 0.027 at 6%.
- The reversal shares describe this model grid, where 108 of the 153 pairs differ in transient recall. The table of causes is what carries over.
- The result is partly true by construction: the simulator defines transient edits, and the persistence metrics were designed to penalise them. The notebook shows each metric responds to that behaviour as intended, not that real models behave this way.

## Implications

- Measure on DECODE how often developers undo a next-step edit within two snapshots. This bounds how much persistence metrics can change model comparisons there.
- Keep one of survival and rollback, and one of lead and line burden. On this model space the second adds no ranking information.
- Stable F1, durability and Future@W each carry distinct information: stable F1 sees transient recall only, while Future@W also sees anticipation.
