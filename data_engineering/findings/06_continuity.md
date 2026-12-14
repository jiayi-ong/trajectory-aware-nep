# 06 · Continuity: findings

Date: 2026-12-14. Notebook: [`notebooks/06_continuity.ipynb`](../notebooks/06_continuity.ipynb). Tables:
`results/06_continuity_*.csv`. Code: `src/nep_data/continuity.py` and `src/nep_data/cut_labels.py`, tested in
`tests/unit/data_engineering/test_data_continuity.py`. Rule: [`protocol.md`](../protocol.md) DR-06.

**Status: provisional (pilot labels `run_0007`).** The teacher's labels enter the rule. Re-run when the
production labels arrive.

## 1. Question

At which steps can persistence follow-up no longer track an edit in the same file?
- How many steps end follow-up, and how many leave it uncertain?
- Does the unresolved follow-up fall on particular languages, sizes, edit sizes or behaviours?
- How sensitive is it to the similarity threshold?
- What are the uncertain steps when read by hand?

**Why it matters.** Persistence counts an edit as lost when a later state of the same file no longer contains it.
Following an edit across a change of file would turn absence elsewhere into false losses. Treating uncertain steps
as unresolved instead gives bounds on the persistence rate ([`docs/data-engineering.md`](../../docs/data-engineering.md)
§6, §13).

## 2. Data read

- **Distinct steps** of notebook 04: 37,277.
- **Teacher labels.** `run_0007` has 302 labels: 286 on distinct steps and 16 on repeat captures that the collapse
  removed.
- **Second readings.** The blind second reading of `run_0007` covers 76 labelled steps.
- **Settings read from notebook 01:**
  - `LOW_SIM` = 0.5, the EDA's dissimilar threshold;
  - `RETURN_SIM` = 0.9, the EDA's A-B-A return.
- **Audit.** 30 low-similarity uncertain steps, drawn with `AUDIT_SEED` = 20261215 and read once by hand.

## 3. Observations

**Follow-up continues across 95.6 % of steps:**

| Status | Reason | Steps | Share |
|---|---|---:|---:|
| continues | | 35,617 | 95.55 % |
| uncertain | low similarity | 1,386 | 3.72 % |
| uncertain | tie of unknown order | 268 | 0.72 % |
| uncertain | both | 4 | 0.01 % |
| ends | teacher `different_file` | 2 | 0.01 % |

- **The teacher's overrides.** Its `same_file` keeps 3 low-similarity steps as `continues`.
- **What decides the status.** With labels on under 1 % of steps, the rule is almost entirely the similarity
  threshold.

**Uncertainty concentrates in large edits and reversals:**

| Target size | Steps | Uncertain |
|---|---:|---:|
| 1 line | 979 | 0.8 % |
| 2–5 lines | 18,613 | 1.1 % |
| 6–20 lines | 10,374 | 0.8 % |
| 21–100 lines | 4,569 | 5.3 % |
| > 100 lines | 2,742 | 41.1 % |

- **Reversals.** 22.7 % of reversal steps are uncertain, against 3.0 % of the others.
- **Other groupings.** Family, size band and split vary from 3.2 % to 5.9 %.

**The threshold moves the count roughly linearly.** Uncertain steps number 1,054, 1,658 and 2,231 at `LOW_SIM` 0.4,
0.5 and 0.6.

**Returns.**
- **Low-similarity steps.** 21 % are followed by a return to the text before them.
- **Ties.** 51 % are followed by a return.

**Read by hand, most uncertain steps are the same file:**

| Code | Steps (of 30) |
|---|---:|
| same file, heavily rewritten | 20 |
| a different file's content | 4 |
| cannot tell | 6 |

- **The same-file cases.** Many are large deletions: the file's opening stays and a long stretch is cut, often within
  seconds.
- **The different-file cases.** They replace a program with another: a different test module, or a CLI script
  replaced by tests.

**The teacher agrees with the similarity rule on the few cases it labels:**
- both of its `different_file` steps are dissimilar;
- a second reading agrees on `same_file` for 75 of 76 steps.

## 4. Interpretation

1. **Low similarity is mostly heavy rewriting, not a change of file.** Roughly two thirds of the audited uncertain
   steps are the same file. A large deletion lowers character similarity as much as a replacement does. Confidence
   medium:
   - one reader coded the audit;
   - the 6 "cannot tell" cases could go either way.
2. **The primary policy is conservative and selective.** Treating uncertain steps as unresolved withholds
   follow-up from 41 % of the largest edits and 23 % of reversals. Persistence estimated only on resolved follow-up
   would describe small, non-reverting edits more than the data does. Confidence high: the shares are counted, not
   estimated.
3. **The teacher contributes little to continuity at pilot scale.** It labels under 1 % of steps and almost always
   says `same_file`. Confidence high for the pilot. Production labels will add `ends` only where they land.

## 5. Implications

1. **Report persistence as bounds, by target-size bin.**
   - The primary policy (unresolved) gives K/N.
   - The alternative policy (observed) gives (K + U)/N.
   - The gap between them is widest for edits of more than 100 lines. A single pooled number would hide this.
2. **The alternative policy is the better point estimate for most uncertain steps.** The audit suggests it is right
   about two times in three. The primary stays as declared, because a false loss is worse than an unresolved
   outcome.
3. **A future rule version could treat large deletions as continuing.** One example is a target mostly contained in
   its source: the EDA's `change_shape` "deletion".
   - This would need a new decision record.
   - It would also need a second audit, because it was suggested by this one.
4. **Keep `LOW_SIM` sensitivity columns in the manifest.** The 0.4 and 0.6 alternatives move about 600 steps each
   way.
