# Trajectory normalization and data export

> **Archived.** This round of data engineering is discontinued and kept as a record. The suite in
> [`data_engineering/notebooks/`](../../notebooks/) covers normalization, segmentation and export instead, and uses
> nothing from this folder. The text below describes the work as it stood on Dec 6, 2026: the boundary detector was
> never validated, and the v1 choices were never adopted.
>
> **Re-running.** The commands assume this folder's former location, `normalization/` at the repository root. Check out
> the tag that marks that state first: `git checkout de-normalization-v1`.

This folder holds the trajectory normalization work, including temporal segmentation (where trajectories are cut). It covers the rule-based boundary detector, the labeling and human-check tools and their findings, and the exporter that turns DECODE into nep_eval's input format (spec §6). It moved here from the separate `decode-nep-capstone` repo, which has the earlier commit history.

**Status (Dec 6, 2026):** the detector is **unvalidated** ([findings/01](findings/01_ai_labeling_and_human_check.md)). The exporter's v0 output passes the spec §6.2 rules under an independent check. The v1 choices in [normalization_decisions.md](docs/normalization_decisions.md) are a draft awaiting team decisions.

## What's here

| Path | Contents |
| --- | --- |
| [`seg/`](seg/) | The pipeline: `load` (DECODE → ordered snapshots), `features` (one row per transition), `detect` (rules and PELT), `sample` (stratified labeling sample), `evaluate` (merge labels and score), `export` (nep_eval JSONL), `copies` (marks repeated examples in an export, so each distinct example can be scored once) |
| [`tests/`](tests/) | End-to-end tests on synthetic trajectories with known boundaries |
| [`docs/pipeline.md`](docs/pipeline.md) | Commands for every stage, and the detector's rules and decisions |
| [`docs/normalization_decisions.md`](docs/normalization_decisions.md) | v1 normalization choices, axis by axis, with evidence, disclosures and open questions (draft) |
| [`notebooks/`](notebooks/) | Exploratory analyses as `# %%` cell scripts that print counts only: `shared_snapshots.py` (snapshots listed under several trajectories), `anchor_population.py` (step size, context exposure, candidate-boundary crossings), `coverage.py` (funnel, kept vs excluded) |
| [`labeling_guide.md`](labeling_guide.md) | The boundary definition and instructions given to labelers |
| [`findings/`](findings/) | Written results, aggregates only |
| [`results/`](results/) | Small aggregate tables, from the v1 export: `v1_cutoff_report.csv` (data kept per gap cutoff and minimum length), `shared_snapshots_v1.csv`, `anchor_population_v1.csv` and `coverage_v1.csv`, plus poster figures in `results/figures/` (aggregates only) |
| [`tools/`](tools/) | `check_export_contract.py` (spec §6.2 check of an export) and `human_check/` (the blind spot-check page builder) |

## Quick start

```bash
cd normalization
pip install -r requirements.txt            # Python 3.11 or 3.12
python -m pytest tests/ -q                 # synthetic data only; writes to normalization/out/test (gitignored)

# Full DECODE run: put the two parquet files in normalization/data/decode/ first (see docs/pipeline.md)
python -m seg.features --input data/decode/ --out out/full/ --workers 4
python -m seg.detect --features out/full/ --out out/full/ --mode offline
python -m seg.export --snapshots out/full/snapshots.parquet --features out/full/transition_features.parquet \
    --segments out/full/segments.parquet --detector-version <commit that ran seg.detect> \
    --out ../data/processed/decode_nep/v0 --studied data/studied/*.txt
python tools/check_export_contract.py ../data/processed/decode_nep/v0
```

`seg.export` refuses to write into a folder that already exists, and records its settings and input hashes in `manifest.yaml` and `export_report.json`. `seg.detect` records its settings, code version and file hashes in `detect_params.json`. The other steps refuse to overwrite any output file that already exists.

## Data rules

This repo is public. **Never commit** DECODE data, exports, snapshots, code from the dataset, label sheets, human-check answers or anything under `out/`. `normalization/.gitignore` blocks the usual file types, but check `git status` before every commit. Trajectory ID lists (the studied and rule-calibration trajectories) live in the gitignored `data/studied/` folder and are passed to the code as files; never write a DECODE ID into code, tests or docs. DECODE requires approved access and is for research use only. Share exports only with teammates approved for DECODE access.

Local working folders that stay off GitHub: `decode_replacement_sample/` (labeling sample inputs), `decode_labeling/` (label sheets and human-check answers), `decode_provisional_sample/` (holds the segments file v0 was built from) and `decode_nep_export/` (exports). The human-check tool reads its folder from `LABELING_DIR`, which defaults to the home directory.
