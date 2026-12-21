# Extra analyses on the saved scores

Descriptive checks of the DeepSeek and Qwen runs. They read the saved predictions and scores of `03_score` and the data export `de-v2.0-dedb4b9b020f`, and they train or generate nothing. The test, its claim rule and its levels were fixed before scoring (`training/decisions/2026-12-19-twenty-hour-design.md`, `metric-assessment/decisions/2026-12-20-report-metric-set.md`). Nothing here is a second test. Every row other than the main test describes the result and supports no claim of its own.

The files hold numbers only: no code from DECODE, and no developer or example identifiers. The script part `cases` of `training/adhoc_analysis/extra_analyses.py` prints dataset code, so it was not run and has no output here.

## Files, per family (`deepseek/`, `qwen/`)

From `training/scripts/extra_analyses.py --all`:

| File | What it holds |
|---|---|
| `models.csv` | Each model on the scored anchors: S and F with precision and recall, exact match, work reduction, coverage, blocks per valid example, share unchanged. The row `next state (perfect)` scores the developers' own next state `y_1` as the prediction |
| `arms.csv` | Mean of each arm over its three seeds, and the ratio B / A |
| `rollback.csv` | Rollback at H = 3 for each model, and pooled over seeds per arm: of the predicted blocks present in `y_1`, the share gone at `y_3`. `share that lasts` = 1 − rollback |
| `block_ratios.csv` | Blocks per training label (train split of `examples.parquet`) against blocks per prediction, arm B / arm A |
| `interaction_checks.csv` | The main test as in `04_compare_arms` (row 0), then: invalid outputs counted as misses (4), without anchors whose next state is a seen accepted completion (5), without the largest developer (6) |
| `developer_spread.csv` | Scored anchors per developer |
| `leave_one_developer_out.csv` | `I` with each developer left out, by rank of anchors; point estimates only |

From `training/adhoc_analysis/extra_analyses.py` (stdout, one file per part):

| File | What it holds |
|---|---|
| `adhoc_persist.txt` | Share of correct predicted blocks still in place at `y_3`, per model, against the developers' own next edits on the same anchors (`REAL EDITS`). Then intact / partly kept / gone shares and stable shares at k = 2, 3, 4, on the scored subset and on all test anchors. The two lines carry the fixed labels "528 scored anchors" and "865 test anchors"; the number after each label is the actual count of the family |
| `adhoc_sens.txt` | The main test again (must equal 04), with developer-balanced weights, without the largest developer, by edit size and by language (JavaScript and TypeScript pooled); then each model's scores with 99% intervals |
| `adhoc_ai.txt` | The main test on developer steps only, and without seen AI insertions; leave-one-developer-out with intervals |
| `adhoc_size.txt` | Share of correct predicted blocks that last, against real next-step blocks of the same size and operation, and against real blocks on the same anchors |
| `adhoc_scores.txt` | Arm means over seeds with 99% intervals for every metric; scores with invalid outputs counted as misses; the margin (half-width of a 95% interval for one proportion) by subgroup |

## Commands

Both scripts need `PYTHONPATH=src`. On Windows, also set `PYTHONUTF8=1`.

```bash
# training/scripts/extra_analyses.py: the storage root holds <family>/runs, <family>/scoring and data/<export>
python training/scripts/extra_analyses.py --all --family deepseek --storage-root <root> --out training/findings/extra_analyses/deepseek
python training/scripts/extra_analyses.py --all --family qwen     --storage-root <root> --out training/findings/extra_analyses/qwen

# training/adhoc_analysis/extra_analyses.py PART ROOT FAMILY, for PART in persist sens ai size scores
python training/adhoc_analysis/extra_analyses.py persist <root> qwen > training/findings/extra_analyses/qwen/adhoc_persist.txt
```

## Checks before use

- Row 0 of `interaction_checks.csv` and the first block of `adhoc_sens.txt` equal section 6 of `training/findings/findings-deepseek-run.md` and `training/findings/findings-qwen-run.md` (`I` = +0.0216 and +0.0208, with the same intervals and seeds).
- A second run of the DeepSeek part of `training/scripts/extra_analyses.py` wrote `models.csv`, `arms.csv`, `rollback.csv` and `block_ratios.csv` byte for byte as before.
