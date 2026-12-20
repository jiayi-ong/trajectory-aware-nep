# 12 · Export to `nep_eval`: findings

Date: 2026-12-14; interpretation of this run 2026-12-19. Notebook: [`notebooks/12_export.ipynb`](../notebooks/12_export.ipynb). Tables:
`results/12_export_*.csv`. Code: `src/nep_data/export.py`, tested in `tests/unit/data_engineering/test_data_export.py`.
Rule: [`protocol.md`](../protocol.md) DR-12.

**Status: run `de-v2.0-labels-run_0007`** ([run note](../../../runs/de-v2.0-labels-run_0007/README.md)). The trajectories, keys, texts and anchors do not depend on the
labels. The segment and stratum fields do, and so does `continuity` on 5 steps.

## 1. Question

Can the evaluation read the constructed data as it is? Does it schedule exactly the anchors the manifest describes?
Where along the path from raw snapshots to exported anchors are rows lost?

**Why it matters.** Weights, windows, follow-up status and strata are attached to anchors by `example_id`. An
evaluation that scheduled even slightly different anchors would attach them to the wrong examples. The audit makes
every loss visible by family and size band ([`docs/data-engineering.md`](../../../../docs/data-engineering.md) §12,
§16.9).

## 2. Data read

- **Distinct states and steps** (04), state grammars (05), continuity (06), segments and strata (09) and the anchor
  manifest (10).
- **Clean snapshots, states and streams** (01).
- **Output:** `data/processed/nep_de_v2/de-v2.0-dedb4b9b020f/` (gitignored), holding:
  - `trajectories.jsonl`, 278 MB;
  - `manifest.yaml`;
  - `anchors.parquet`.

## 3. Observations

**Verification with `nep_eval`.**

| Check | Result |
|---|---|
| `load_trajectories` (data contract) | 3,212 trajectories, 40,489 steps, no error |
| `load_manifest` | required keys present |
| `select_split(..., "developer_disjoint")` | passes; train 2,561, validation 340, test 311 trajectories |
| `build_schedule` anchors against manifest anchors | 37,277 = 37,277, matched one to one, same split and follow-up |
| exported texts against distinct states | 0 mismatches |
| version on a second run | unchanged |

**Languages:** python 2,322, javascript 570, typescript 295, text 25.

**Path from raw snapshots.**

| Stage | All | JS/TS | Python | Unknown |
|---|---:|---:|---:|---:|
| raw snapshots | 37,740 | 9,676 | 28,003 | 61 |
| kept snapshots | 36,479 | 9,393 | 27,027 | 59 |
| clean states (with y₀) | 41,834 | 10,743 | 31,008 | 83 |
| distinct states | 40,541 | 10,344 | 30,114 | 83 |
| anchors = exported anchors | 37,277 | 9,465 | 27,756 | 56 |
| streams / exported | 3,265 / 3,212 | 880 / 865 | 2,358 / 2,322 | 27 / 25 |

- **From distinct steps to exported anchors, retention is 1.0** in every target-size bin and for reversals.
- **53 streams are left out,** holding 49 kept snapshots:
  - 52 have a single distinct state;
  - 1 had every snapshot dropped.
  35 of them are large-file streams, so the ≥ 10k band exports 467 of its 503 streams.

## 4. Interpretation

1. **The evaluation can consume this construction directly.** Its anchor set is the manifest's. So weights, windows,
   follow-up and strata join by `example_id` without loss. Confidence high: these are exact equality checks.
2. **No step-level selection happens at export.** Every loss is upstream and documented:
   - dropped snapshots (01);
   - consecutive repeats (04);
   - one-state streams.
   Confidence high.
3. **One-state streams are mostly large files.** They are likely files opened and captured once, and the evaluation
   cannot use them. Their exclusion shifts the size-band mix very slightly: ≥ 10k streams are 15.4 % of all streams
   and 14.5 % of exported ones. Confidence high.

## 5. Implications

1. **Point the evaluation at `data/processed/nep_de_v2/de-v2.0-dedb4b9b020f/`.**
   - Use `trajectories.jsonl` as the dataset, with `manifest.yaml` as its manifest.
   - Join `anchors.parquet` on `example_id` for weights, window exposure, follow-up status and strata.
2. **An export version is written once.** Running notebook 12 again checks the files and leaves them untouched, because
   training and scoring record their hashes. Other labels change the step metadata (segments, strata), so they give a
   new version folder, and earlier exports stay valid for the runs that used them.
3. **Do not use `segment_*` or `stratum_*` as ground truth or as a model input.** They describe pauses and sizes, as
   notebooks 08 and 09 explain.
4. **The JS/TS language is per stream.** 144 streams switch grammar between states (notebook 05), and their language
   is the majority one. Prompts for these streams name one language even where some states parse only as the other.
