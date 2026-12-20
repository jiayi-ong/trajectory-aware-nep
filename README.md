# nep_eval: an offline evaluation harness for next-edit prediction

`nep_eval` measures how well a language model predicts the **next version of a code file** from the file's editing history. It treats editing as a *trajectory* of code states. It runs a model over every anchor of every trajectory, scores the predictions against the observed next states, and reports pooled metrics with cluster-bootstrap confidence intervals and paired comparisons between experimental conditions.

It is a research prototype. The code favours transparent, auditable methodology over generality. Every score comes with its eligible population and coverage, and no failure is silently dropped.

> **Status: iteration 1.** The full pipeline (inference with resume, scoring, analysis) is implemented for metrics 1–5. The temporal metrics 6–10 need a retention policy that hasn't been defined yet. See [Scope and limitations](#scope-and-limitations).

## Contents
- [nep\_eval: an offline evaluation harness for next-edit prediction](#nep_eval-an-offline-evaluation-harness-for-next-edit-prediction)
  - [Contents](#contents)
  - [How it works](#how-it-works)
  - [Metrics](#metrics)
  - [Installation](#installation)
  - [Quick start](#quick-start)
  - [Running an evaluation on your own data](#running-an-evaluation-on-your-own-data)
  - [Output layout](#output-layout)
  - [Repository layout](#repository-layout)
  - [Testing](#testing)
  - [Reproducibility](#reproducibility)
  - [Scope and limitations](#scope-and-limitations)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [License](#license)
- [No license has been chosen for this repository yet.](#no-license-has-been-chosen-for-this-repository-yet)

## How it works

The evaluation runs as three separate stages. Each stage reads the previous stage's saved outputs and writes a new directory. No stage modifies another stage's output.

```
trajectories.jsonl ──► 1. inference ──► runs/<run_id>/
                                         │  raw observations, schedule, fingerprint
                                         ▼
                       2. scoring   ──► processed/<processing_id>/
                                         │  examples.parquet, blocks.parquet
                                         ▼
                       3. analysis  ──► analysis/<analysis_id>/
                                            score tables, comparisons, figures
```

| Stage | Notebook | What it does | Boundary |
|---|---|---|---|
| Inference | `notebooks/01_inference.ipynb` | Builds the schedule of examples, renders prompts, generates predictions, and appends every attempt to disk as it finishes. Resumes interrupted runs. | Saves raw observations only. Calculates no scores. |
| Scoring | `notebooks/02_scoring.ipynb` | Resolves each scheduled example to one status, parses outputs, joins references, and computes per-example and per-edit-block evidence. Also scores the no-change baseline. | Never runs the model or modifies a run. |
| Analysis | `notebooks/03_analysis.ipynb` | Checks that conditions are comparable, then builds bootstrap intervals, paired comparisons, breakdowns, performance tables and figures, one step per cell. | Loads no model weights. |

Key guarantees:
- **No target leakage.** Prompt rendering only receives the trajectory up to the anchor.
- **Nothing is lost on interruption.** Observations are appended as they complete. Resume checks a fingerprint of every output-determining input and regenerates only unfinished work.
- **Alignment by ID, never by position.** Each result is keyed by `(example_id, candidate_index)`.
- **Failures stay visible.** Failed, skipped and missing examples stay in the schedule and count against coverage.
- **Pooled, not averaged.** Pooled metrics are recomputed from summed counts, including inside every bootstrap replicate.

## Metrics

Iteration 1 implements metrics 1–5 of [`docs/project-context.md`](docs/project-context.md#evaluation-metrics):

| # | Metric | Pooled value | Population |
|---|---|---|---|
| 1 | Exact match `EM_h` at horizon `h` | share of exact full-state matches; invalid predictions count as misses (a valid-only rate is also reported) | scheduled examples with an observed state at offset `h`; others are censored |
| 2 | Whole-file line Jaccard | macro mean (labelled) | valid predictions |
| 3 | Edit precision, recall and micro-F1 | ratio of summed match credit to summed block counts | valid predictions |
| 4 | False-intervention rate | share of no-edit targets where the model proposes an edit | valid predictions with no reference edit |
| 5 | Work reduction | `1 − Σ remaining work / Σ needed work` | valid predictions whose target has an edit |

Edit blocks come from a versioned line diff (`diff_v1`). They are matched one-to-one with the credit `q = L · C · O`: location, content (exact LCS) and operation (`match_v1`). Outputs are parsed with `fenced_v1`. Changing any of these changes the versioned name recorded in provenance.

## Installation

You need Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url>
cd trajectory-aware-nep

uv sync --extra test --extra llm --extra parsing              # CPU: tests, scoring, analysis and the dummy backend
uv sync --extra test --extra llm --extra parsing --extra hf   # adds torch and transformers for the Hugging Face backend
```

Scoring, analysis and the test suite never import torch. They run on CPU without model weights. With plain pip, use `pip install -e ".[test,llm,parsing]"` (add `hf` for the model backend).

## Quick start

The repository includes a small simulated dataset (`tests/fixtures/`) and a deterministic dummy model. With them you can run the whole pipeline in seconds, without a GPU or downloads.

**Notebooks.** Open and run `notebooks/01_inference.ipynb`, `02_scoring.ipynb` and `03_analysis.ipynb` in order. They use the CI configs in `configs/ci/` and write to `outputs/`. To run them headless:

```bash
uv run --with nbclient --with ipykernel jupyter-execute --inplace notebooks/01_inference.ipynb
uv run --with nbclient --with ipykernel jupyter-execute --inplace notebooks/02_scoring.ipynb
uv run --with nbclient --with ipykernel jupyter-execute --inplace notebooks/03_analysis.ipynb
```

**Python.** From the repository root:

```python
from pathlib import Path

from nep_eval.config import InferenceConfig, ScoringConfig, load_config
from nep_eval.inference.main import run_inference
from nep_eval.scoring.main import run_scoring

run_dir = run_inference(load_config(Path("configs/ci/inference_cap3.yaml"), InferenceConfig))
model = run_scoring(load_config(Path("configs/ci/scoring_cap3.yaml"), ScoringConfig))
baseline = run_scoring(load_config(Path("configs/ci/scoring_baseline.yaml"), ScoringConfig))
```

This writes `out/ci/runs/ci_cap3/` and `out/ci/processed/{ci_cap3,ci_no_change}/`. The analysis is deliberately not a single function. Follow the steps in `notebooks/03_analysis.ipynb`, which call `nep_eval.analysis.conditions`, `.scores`, `.comparisons` and `.tables` one at a time, so each intermediate result can be inspected.

## Running an evaluation on your own data

1. **Prepare the data.** Write one trajectory per line to a JSONL file, with a small YAML manifest beside it (`dataset_name`, `dataset_version`, `normalization`):

   ```json
   {"trajectory_id": "t001", "developer_id": "d07", "work_id": "w03", "split": "test",
    "language": "python", "metadata": {},
    "steps": [{"step_index": 0, "metadata": {},
               "files": [{"file_id": "w03/analysis.py", "content": "...", "cursor": null}]}]}
   ```

   Each trajectory needs at least two steps, with contiguous `step_index` values, and exactly one file with the same `file_id` at every step. Loading fails fast on any violation. The data contract is in spec §6 ([design](docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md)).

2. **Run inference.** Copy [`configs/inference/example.yaml`](configs/inference/example.yaml) and fill in the model (a Hugging Face model id with a pinned 40-character commit revision), prompt, context cap, token budgets, devices and decoding. CPU is the default. List `cuda:<i>` devices to run one worker per GPU. On Colab or Kaggle, uncomment the platform-setup cell and point `output_root` at persistent storage. To resume after an interruption, run the same config again.

3. **Score.** Copy [`configs/scoring/example.yaml`](configs/scoring/example.yaml) once with `predictions: model` and once with `predictions: no_change`, for the baseline. Scoring checks that the dataset file is byte-identical to the one the run used.

4. **Analyse.** Copy [`configs/analysis/example.yaml`](configs/analysis/example.yaml): list the processed directories, choose `cluster_unit` (`developer_id` is the primary unit), the number of replicates and seed, and the paired comparisons (`up_to` or `exact` context matching).

Each notebook's config cell names the config file it loads (`CONFIG_PATH`) and the few fields it overrides for the CI fixture. Point it at your own copies and remove any override you don't want.

Conditions are only compared when they share the same scheduled examples, `em_horizons`, dataset checksum and parser, diff and match versions. Otherwise the analysis raises.

## Output layout

```
<output_root>/
  runs/<run_id>/                      # inference: written once, then append-only
    run_config.yaml  manifest.yaml  fingerprint.json  schedule.jsonl  segments.jsonl
    observations/seg<S>-w<W>.jsonl    # one record per attempt, per segment and worker
    workers/  logs/
  processed/<processing_id>/          # scoring: a new directory per processing
    examples.parquet                  # one row per scheduled example, all evidence for metrics 1-5
    blocks.parquet                    # one row per predicted or reference edit block
    processing_config.yaml  provenance.json
  analysis/<analysis_id>/             # analysis: a new directory per analysis
    score_table.csv  comparisons.csv  breakdown_<column>.csv  performance.csv
    fig_jaccard_hist.png  fig_latency_hist.png
    analysis_config.yaml  provenance.json
```

None of these directories is ever overwritten: scoring and analysis raise if their output directory already exists.

## Repository layout

```
src/nep_eval/          # reusable, tested logic
  config.py  data.py  provenance.py  store.py      # configs, data contract, provenance, observation files
  anchors.py  diffs.py  prompts.py  parsing.py     # examples, line diffs, prompt templates, output parser
  matching.py  metrics/                            # block matching and metrics 1-5
  generators/          # generator protocol, dummy and Hugging Face causal backends
  inference/           # run directory, work accounting, workers, orchestration
  scoring/             # status resolution, per-example rows, output tables
  analysis/            # loading and checks, bootstrap, scores, comparisons, tables, figures
src/nep_data/          # steps of the data-engineering suite: clean streams, states, splits, segments, manifest, export
src/nep_eda/           # functions shared by the EDA notebooks
src/nep_traj_analysis/  # package of llm-trajectory-analysis/
notebooks/             # one notebook per stage (orchestration only)
configs/               # example configs for real runs; ci/ configs for the fixture
tests/                 # unit/, integration/, fixtures/ with hand-derived expected scores
docs/                  # project context, iteration 1 design spec and plans
eda/                   # EDA and validation of raw coding sequences: notebooks/, findings/, results/
data_engineering/      # from DECODE to evaluation data: protocol.md, notebooks/, findings/, results/; saved runs/, discontinued rounds in archive/
llm-trajectory-analysis/  # LLM-assisted trajectory analysis of raw DECODE data: configs/, scripts/, notebooks/, results/, findings/
data/                  # gitignored: raw/ and processed/ data, never committed
scripts/               # reserved for later work
```

## Testing

```bash
uv run pytest -m "not hf"   # the CI suite: unit and end-to-end tests, CPU only, no torch
uv run pytest -m hf         # Hugging Face smoke tests; needs the hf extra and downloads a tiny model
```

The end-to-end test (`tests/integration/test_pipeline.py`) runs inference, scoring and analysis on six simulated trajectories from three developers, with the dummy model. It compares every per-example value, pooled value and population count with `tests/fixtures/expected_scores.yaml`. Those values were derived by hand in [`expected_scores_derivation.md`](tests/fixtures/expected_scores_derivation.md), never by the code under test. The same suite covers resuming after an interrupted write and refusing to compare conditions with different schedules. GitHub Actions runs it on every push and pull request.

## Reproducibility

- Every stage saves its resolved config. Processed and analysis directories also save a `provenance.json`: git commit, Python, platform and package versions. In a run, each line of `segments.jsonl` holds the same provenance with the batch size and devices of that (re)start, and `workers/` records each worker's device, model and library details.
- A run's fingerprint hashes every input that determines model outputs: dataset and manifest checksums, schedule, prompt version, model revision, decoding and budgets. A resume with different inputs raises.
- Randomness has separate, recorded seeds: `generation_seed`, from which sampling derives one seed per request so sampled output doesn't depend on batching or resume, and `bootstrap_seed`.
- Exact reproducibility across different hardware or software is not claimed.

## Scope and limitations

- Metrics 6–10 (temporal stability, durability, lead time and survival) aren't implemented. They need a retention policy that hasn't been defined yet.
- Only candidate 0 is scored (`candidate_policy: first`), and states hold a single file.
- One prompt template (`basic_diffs_v1`, completion format) and one parser (`fenced_v1`). Model backends: Hugging Face causal LMs and the CI dummy. Data parallelism only, with one model copy per device.
- Statistical inference is limited to cluster-bootstrap percentile intervals and paired differences.
- Metrics are offline text measurements of observed edits. They don't establish semantic correctness, developer intent or time saved.

## Documentation

- [`docs/project-context.md`](docs/project-context.md): research goals, requirements and metric definitions.
- [`docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md`](docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md): the iteration 1 design. Code comments cite its sections as "spec N".
- [`eda/README.md`](eda/README.md): the checks of the raw DECODE data, with the [findings and data-level decisions](eda/findings/consolidated_findings_and_decisions.md).
- [`data_engineering/README.md`](data_engineering/README.md): how the evaluation data is built from DECODE, and its saved runs. Its rules: [`data_engineering/protocol.md`](data_engineering/protocol.md).
- Guiding principles: [data engineering](docs/data-engineering.md), [trajectory normalization](docs/trajectory_normalization.md), [behavioral segmentation](docs/behavioral_segmentation.md) and [evaluation](docs/nep-evaluation.md).
- [`docs/llm-assisted-trajectory-analysis.md`](docs/llm-assisted-trajectory-analysis.md): the LLM-assisted trajectory analysis spec.
- [`docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md`](docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md): its design. Code in `src/nep_traj_analysis/` cites its sections as "design N". Running it: [`llm-trajectory-analysis/README.md`](llm-trajectory-analysis/README.md).
- [`docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md`](docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md): the design of the change-point labels that the data-engineering suite uses.
- [`docs/superpowers/specs/2026-12-14-human-labelling-design.md`](docs/superpowers/specs/2026-12-14-human-labelling-design.md): the design of the batches in which people check those labels.
- [`docs/superpowers/plans/`](docs/superpowers/plans/): implementation and restructure records.

## Contributing

See [`CONTRIBUTION.md`](CONTRIBUTION.md) for the development workflow, and [`CLAUDE.md`](CLAUDE.md) for the coding and experimental-hygiene rules that all changes follow.

## License

No license has been chosen for this repository yet.
