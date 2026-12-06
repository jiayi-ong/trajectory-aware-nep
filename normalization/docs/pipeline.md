# Segmentation pipeline: commands and rules

Run every command from the `normalization/` folder. This page moved here from the original `decode-nep-capstone` README.

Splits DECODE edit trajectories into segments of one coding activity, without an LLM on every example.
Covers tracker rows 65 (features), 45 (sample), 46 (labeling kit), 66 (detector) and 67 (evaluation).

## Setup

```bash
pip install -r requirements.txt
```

Put the two DECODE parquet files (HF `jtliang/decode`, `data/train-0000{0,1}-of-00002.parquet`) in `normalization/data/decode/`. That folder is gitignored; never commit DECODE data. The ID lists that `--known-ids` and `--studied` read live in `normalization/data/studied/`, which is gitignored too.

## Run

```bash
# Row 65: one row per neighboring pair of states  -> out/transition_features.parquet
python -m seg.features --input data/decode/ --out out/ --workers 4

# Row 66: boundary detector  -> out/transition_predictions.parquet, out/segments.parquet, out/detect_params.json
python -m seg.detect --features out/ --out out/ --mode online          # past-only rules (live-safe)
python -m seg.detect --features out/ --out out/ --mode offline         # + look-ahead "detour returns" rule
python -m seg.detect --features out/ --out out/ --detector pelt --pen 0.2

# Row 45 + 46 kit: stratified sample, two blank label sheets, rendered diffs
python -m seg.sample --features out/ --out out/labeling --target 70 --known-ids data/studied/rule_calibration.txt

# Row 46 after both reviewers finish: agreement + merged sheet (resolve blank final_boundary rows by hand)
python -m seg.evaluate merge --a out/labeling/label_sheet_A.xlsx --b out/labeling/label_sheet_B.xlsx \
    --out out/labeling/merged_labels.xlsx

# Row 67: tune on half the labeled trajectories, report the held-out half
python -m seg.evaluate score --features out/ --labels out/labeling/merged_labels.xlsx --out out/eval \
    --known-ids data/studied/rule_calibration.txt
```

Every step refuses to overwrite an output file that already exists. Choose a new `--out`, or move the old files away first.

Tests (synthetic data with known boundaries): `python -m pytest tests/ -q`

## Decisions to confirm with the team

| Decision | Current rule | Why / who to check with |
| --- | --- | --- |
| Code state | `edit_full_file` | Findings doc calls it the strongest candidate. Garima (rows 8–10) |
| Trajectory key | `outcome_completion_id` | Paper's grouping |
| Order | `edit_timestamp`, then `edit_completion_id`, then raw row | Ties (361 trajectories) are ordered arbitrarily but reproducibly; `tied_timestamp` flags them |
| Duplicate events | Same (ID, edit_completion_id) → keep first | A later state equal to an earlier one is kept (legitimate return) |
| Outcome variants | Not a hard split; `variant_switch` feature | 42% of IDs have >1 variant, but they mostly interleave (A B A B); variant evidence alone never creates a boundary |
| Empty / "None" states | Kept and flagged; next transition compares to the last non-empty state | Avoids two fake huge rewrites |
| Reversion | S_i closer to some S_j (j < i−1, last 10 states, or exact hash anywhere) than to S_{i−1} | Not a boundary; flagged |

## Detector rules (`seg/detect.py`)

| Signal | Score | Online-safe |
| --- | --- | --- |
| First appearance of a new outcome variant (switching back to one already seen adds nothing) | +0.5 | yes |
| Offline: …and the previous variant never reappears | +0.25 | **no** |
| Gap > `gap_hours` and line similarity < 0.7 | +1.0 | yes |
| Gap > `gap_hours`, smaller change | +0.5 | yes |
| Line similarity < `theta`, not a reversion, not refactor-like (token Jaccard < 0.85) | +1.0 | yes |
| …and the changed definitions don't overlap the previous transition's | +0.25 | yes |
| S_i is a return to earlier code (reversion flag) | ×0.3 | yes |
| Offline: within 5 snapshots the code returns to the pre-transition state (≥ 0.8 similar, and ≥ 0.3 more similar than S_i) | ×0.3 | **no** |

Boundary if score ≥ 1.0; confidence = score / 2 (capped at 1). Transitions into an empty state never fire.
Defaults: `theta` = 0.5, `gap_hours` = 2 (Oct 22 meeting: treat 1–3 h windows as one activity). `evaluate score` grid-searches both.

## Output: segments.parquet

`outcome_completion_id, segment_id, segment_no, start_idx, end_idx, n_states, boundary_confidence, rules_fired`.

`detect_params.json`, written next to it, records the detector (`rules-online`, `rules-offline` or `pelt`), its parameters, the git commit, a SHA-256 of `seg/detect.py` (the commit alone does not identify uncommitted code), and the SHA-256 of `transition_features.parquet`, `transition_predictions.parquet` and `segments.parquet`.
Raw histories stay in `snapshots.parquet` (with `source_row` back to the raw release), so nothing is lost by segmenting.
