# 07 · Horizons: findings

Date: 2026-12-07. Notebook: [`notebooks/07_horizons.ipynb`](../notebooks/07_horizons.ipynb). Tables: `results/07_horizons_*.csv`.

Sources:
- Numbers come from the notebook.
- **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md) §5.3, step 7.

## 1. Question

run_0002 asked which horizon axis keeps reversals and makes trajectories comparable: snapshots, elapsed time or line work.

The project context already fixes the offsets of metrics 1 and 6–9 in recorded states, and uses line-work progress for metric 10. So this notebook measures four things:
- what a horizon of $h$ states means in time and in lines;
- whether that is comparable across trajectories;
- how much follow-up each $h$ leaves;
- whether thinning a trajectory along time or line work hides near returns.

## 2. Data read

- **Inputs:**
  - notebook 01: snapshots, times and texts;
  - notebook 03: states;
  - notebook 04: edits, line work and near-return margins.
- **Config:** new section `horizons` in `data_engineering/configs/notebooks.yaml`:
  - offsets {1, 2, 4, 8};
  - a 15-minute reference;
  - clear returns at margin > 0.05;
  - three resampling grids.
- **Anchors:** 29,817, one per edit, in 3,851 sessions. A session with a single state has no anchor.
- **The resampling test** runs on the exploration subset: 303 sessions of 200 train streams, weighted by inverse inclusion probability.
- **Check:** recomputing the margins on all states reproduces notebook 04 exactly.
- No new `src` code. The resampling and ICC helpers are single-use and stay in the notebook.

## 3. Observations

**Follow-up and what a horizon spans** (anchors with complete follow-up)

| h | Complete follow-up | Sessions | Elapsed: median [p10, p90] | Beyond 15 min | Line work: median [p10, p90] |
|---:|---:|---:|---|---:|---|
| 1 | 100 % | 3,851 | 52 s [15 s, 17 min] | 11 % | 5 [2, 58] |
| 2 | 87 % | 2,874 | 2.4 min [42 s, 37 min] | 19 % | 12 [5, 114] |
| 4 | 70 % | 1,834 | 6.4 min [1.8 min, 72 min] | 31 % | 27 [12, 210] |
| 8 | 50 % | 1,008 | 16 min [4.7 min, 2.1 h] | 52 % | 60 [27, 374] |

Python and JS/TS differ by at most 2 percentage points in follow-up.

**Comparability** (intraclass correlation of log values; $h = 4$ uses non-overlapping anchors)

| h | Grouped by | Elapsed time | Line work |
|---:|---|---:|---:|
| 1 | developer | 0.08 | 0.19 |
| 1 | session | 0.19 | 0.33 |
| 4 | developer | 0.15 | 0.28 |
| 4 | session | 0.29 | 0.44 |

**Snapshots or states**
- **The next snapshot inside a session:** 91.1 % change content, 4.2 % are identical, 2.8 % change only whitespace or layout, and 1.8 % change only comments.
- **Targets $h$ states ahead that lie more than $h$ snapshots ahead:** 6 % at $h = 2$, 16 % at $h = 4$ and 31 % at $h = 8$ (mean 8.6 snapshots).

**Near returns after resampling** (845 returns with margin > 0, 222 clear ones with margin > 0.05; share still visible)

| States kept | Every m-th state | Time grid | Line-work grid |
|---|---|---|---|
| about 0.56–0.62 | 0.48 · clear 0.44 | 0.54 · clear 0.75 | 0.65 · clear 0.95 |
| about 0.33–0.36 | 0.25 · clear 0.26 | 0.29 · clear 0.40 | 0.41 · clear 0.86 |
| about 0.23–0.24 | 0.16 · clear 0.10 | 0.16 · clear 0.24 | 0.26 · clear 0.46 |

- A 5-line grid keeps 80 % of states and 99 % of clear returns.
- Resampling creates spurious returns at most 3.3 % of the time.

**Runtime:** 1–2.5 minutes depending on the machine's load; the 17 resamplings take 50–110 s. Peak memory is 1.4 GB.

## 4. Interpretation

1. **Long horizons change the population and the task.** Confidence: high.
   - At $h = 8$, half of the anchors lack follow-up, and the rest come from the longest sessions.
   - Half of those targets lie more than 15 minutes ahead, beyond the paper's drop in edit volume [P] and the typical segment of notebook 05.
2. **"h states ahead" is not a comparable distance across sessions.** Confidence: medium. ICC is an ANOVA estimate on skewed data.
   - A third to 44 % of the variation in line work per horizon lies between sessions.
   - Comparisons between models on the same anchors are unaffected.
   - Comparisons across strata or datasets at a fixed $h$ confound step size with difficulty.
3. **The snapshot and state axes differ mainly in whether no-edit targets exist.** Confidence: high.
   - Metric 4 needs no-edit targets.
   - On the snapshot axis they are mostly duplicate captures (notebook 03).
   - On the state axis there are none.
4. **If trajectories are ever thinned, thin along line work.** Confidence: medium (subset, no intervals).
   - It keeps clear reversals far better than time or state count at the same compression. A clear return undoes many lines, so it crosses grid lines.
   - Small returns are lost on every axis.
   - The evaluation itself uses all recorded states, so this matters for training-context budgets, not for scoring.

## 5. Implications for data engineering

- **Use** `anchor_horizons.parquet` in `outputs/data_engineering/07_horizons/`. It has one row per anchor and $h$: complete, elapsed seconds, line work to the target, and snapshot offset. Notebook 08 builds the (N, H) windows from it.
- **My calls:**
  - **Anchor and target.** The anchor is a state's last snapshot, and the target is the first snapshot of state $a + h$.
  - **Line work** to the target includes the first step ($W_i + u_{i,h}$).
  - **Clear returns** are margins above 0.05.
  - **The grid rule** keeps the first state after each grid line, plus the session's first and last states.
  - **The resampling test** runs on the HT-weighted subset rather than the full data, which would cost about 8× more per grid.
- **Open decisions for the researcher:**
  1. **What counts as a "recorded state"** for targets? Normalized states make metric 4 unavailable; raw snapshots make metric 4 rest mostly on duplicate captures. **My lean:** collapse only exact repeats, and let the declared diff policy decide whether whitespace-only targets count as no-edit.
  2. **The primary horizon.** I suggest $H \le 4$: it keeps 70 % of anchors and mostly stays within one piece of work.
  3. **Reporting by step size.** Should fixed-$h$ results also be reported by the line work to the target?
- **Not done:**
  - intervals for the resampling shares;
  - the full-data resampling;
  - metric-specific eligibility, which needs the declared $k$, $W$ and $H$ (notebook 08 counts windows for $N, H \in \{1, 2, 4, 8\}$).
