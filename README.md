# nep_eval: an offline evaluation harness for next-edit prediction

`nep_eval` measures how well a language model predicts the **next version of a code file** from the file's editing history. It treats editing as a *trajectory* of code states. It runs a model over every anchor of every trajectory, scores the predictions against the observed next states, and reports pooled metrics with cluster-bootstrap confidence intervals and paired comparisons between experimental conditions.

It is a research prototype. The code favours transparent, auditable methodology over generality. Every score comes with its eligible population and coverage, and no failure is silently dropped.

> **Status: iteration 1.** The full pipeline (inference with resume, scoring, analysis) is implemented. Metrics 1–5 are the conventional metrics. The temporal metrics (stable F1, future-at-W, durability, rollback) can be scored, but their retention rule must be accepted before their results are interpreted. See [Scope and limitations](#scope-and-limitations).

## Contents
- [nep\_eval: an offline evaluation harness for next-edit prediction](#nep_eval-an-offline-evaluation-harness-for-next-edit-prediction)
  - [Contents](#contents)
  - [How it works](#how-it-works)
  - [Metrics](#metrics)
  - [Installation](#installation)
  - [Quick start](#quick-start)
  - [Repository layout](#repository-layout)
  - [Testing](#testing)
  - [Reproducibility](#reproducibility)
  - [Scope and limitations](#scope-and-limitations)
  - [Documentation](#documentation)
  - [Contributing](#contributing)
  - [License](#license)
- [No license has been chosen for this repository yet.](#no-license-has-been-chosen-for-this-repository-yet)

## How it works

The evaluation runs as three separate stages, each a notebook in [`evaluation/notebooks/`](evaluation/notebooks/). Each stage reads the previous stage's saved outputs and writes a new folder. No stage modifies another stage's output.

```
dataset ──► inference ──► runs/<run_id>/                      raw observations (code-bearing)
                              ▼
            scoring   ──► scored/<run_id>/<scoring_id>/       one run per execution, mostly code-free
                              ▼
            analysis  ──► evaluation/analyses/<analysis_id>/  tables, figures, executed notebook (code-free)
```

The stages, their settings, the Colab workflow, the Drive layout, versioning and what may be committed are described in [`evaluation/README.md`](evaluation/README.md).

Key guarantees:
- **No target leakage.** Prompt rendering only receives the trajectory up to the anchor.
- **Nothing is lost on interruption.** Observations are appended as they complete. Resume checks a fingerprint of every output-determining input and regenerates only unfinished work.
- **Alignment by ID, never by position.** Each result is keyed by `(example_id, candidate_index)`.
- **Failures stay visible.** Failed, skipped and missing examples stay in the schedule and count against coverage.
- **Pooled, not averaged.** Pooled metrics are recomputed from summed counts, including inside every bootstrap replicate.

## Metrics

The tables below list metrics 1–5 of [`docs/project-context.md`](docs/project-context.md#evaluation-metrics):

| # | Metric | Pooled value | Population |
|---|---|---|---|
| 1 | Exact match `EM_h` at horizon `h` | share of exact full-state matches; invalid predictions count as misses (a valid-only rate is also reported) | scheduled examples with an observed state at offset `h`; others are censored |
| 2 | Whole-file line Jaccard | macro mean (labelled) | valid predictions |
| 3 | Edit precision, recall and micro-F1 | ratio of summed match credit to summed block counts | valid predictions |
| 4 | False-intervention rate | share of no-edit targets where the model proposes an edit | valid predictions with no reference edit |
| 5 | Work reduction | `1 − Σ remaining work / Σ needed work` | valid predictions whose target has an edit |

Edit blocks come from a versioned line diff (`diff_v1`). They are matched one-to-one with the credit `q = L · C · O`: location, content (exact LCS) and operation (`match_v1`). Outputs are parsed with `fenced_v1`. Changing any of these changes the versioned name recorded in each scored folder's `scoring_metadata.json`.

## Installation

You need Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url>
cd trajectory-aware-nep

uv sync --extra test --extra llm --extra parsing              # CPU: tests, scoring, analysis and the dummy backend
uv sync --extra test --extra llm --extra parsing --extra hf   # adds torch, transformers and peft for the Hugging Face backend and training
```

Scoring, analysis and the test suite never import torch. They run on CPU without model weights. With plain pip, use `pip install -e ".[test,llm,parsing]"` (add `hf` for the model backend).

## Quick start

The repository includes a small simulated dataset (`tests/fixtures/`) and a deterministic dummy model. With them you can run the whole pipeline in seconds, without a GPU or downloads. The templates in `evaluation/notebooks/` use these by default and write only under the gitignored `outputs/ci/`.

Open and run `inference.ipynb`, `scoring_v1.ipynb` and `analysis_v1.ipynb` in order. To run them headless, from the repository root:

```bash
uv run --with nbclient --with ipykernel jupyter-execute --inplace evaluation/notebooks/inference.ipynb
```

Do the same for `scoring_v1.ipynb` and `analysis_v1.ipynb`, in that order. Executing a template fills it with outputs, so clear the outputs again before committing a template. The test `tests/integration/test_notebooks.py` runs the whole chain in memory.

To run on your own data and on Colab, see [`evaluation/README.md`](evaluation/README.md).

## Repository layout

```
src/nep_eval/          # reusable, tested logic
  config.py  data.py  provenance.py  store.py      # configs, data contract, provenance, observation files
  anchors.py  diffs.py  prompts.py  parsing.py     # examples, line diffs, prompt templates, output parser
  matching.py  metrics/                            # block matching and the metrics
  generators/          # generator protocol, dummy and Hugging Face causal backends
  inference/           # run directory, sessions, work accounting, workers
  scoring/             # status resolution, parsing, metric inputs, output tables, the scored folder
  analysis/            # gathering and checks, descriptive tables, paired tests, flips, power, output checks
src/nep_assess/        # metric assessment: simulated developers, scenario cases, metric runs, bootstrap statistics
src/nep_train/         # fine-tuning: example tables and labels, the training loop, the scoring plan, the arm comparison
src/nep_data/          # steps of the data-engineering suite: clean streams, states, splits, segments, manifest, export
src/nep_eda/           # functions shared by the EDA notebooks
src/nep_traj_analysis/  # package of llm-trajectory-analysis/
evaluation/            # the pipeline: notebooks/, configs/, methods/, analyses/ (see evaluation/README.md)
tests/                 # unit/, integration/, fixtures/ with hand-derived expected scores
docs/                  # project context, design specs and plans
eda/                   # EDA and validation of raw coding sequences: notebooks/, findings/, results/
data_engineering/      # from DECODE to evaluation data: protocol.md, notebooks/, findings/, results/; saved runs/, discontinued rounds in archive/
llm-trajectory-analysis/  # LLM-assisted trajectory analysis of raw DECODE data: configs/, scripts/, notebooks/, results/, findings/
metric-assessment/     # assessment of the candidate metrics: notebooks/, findings/, results/, configs/, decisions/
training/              # fine-tuning of two model families on two training targets: notebooks/, configs/, decisions/, findings/, gcp/
report/                # the interim project report: main.tex, its NeurIPS style file and bibliography
data/                  # gitignored: raw/ and processed/ data, never committed
scripts/               # reserved for later work
```

## Testing

```bash
uv run pytest -m "not hf and not llm and not torch"   # the CI test job: unit and end-to-end tests, CPU only, no torch
uv run pytest -m "torch and not hf"                   # the CI train job: needs the hf extra, no downloads
uv run pytest -m hf                                   # Hugging Face smoke tests; needs the hf extra and downloads a tiny model
```

The end-to-end tests run the three notebooks on six simulated trajectories from three developers, with the dummy model. They compare every per-example value and pooled value with `tests/fixtures/expected_scores.yaml`. Those values were derived by hand in [`expected_scores_derivation.md`](tests/fixtures/expected_scores_derivation.md), never by the code under test. The same suite covers resuming after an interrupted write and refusing to compare conditions with different schedules. GitHub Actions runs it on every push and pull request.

## Reproducibility

- Every stage saves its resolved config or settings, and the provenance: git commit, Python, platform and package versions. A run saves it in `run_metadata.json`, a scored folder in `scoring_metadata.json`, and an analysis in `metadata.json` (its settings in `settings.json`). In a run, each line of `sessions.jsonl` holds the same provenance with the runtime settings of that session, and `workers/` records each worker's device, model and library details. Commit code changes before running a stage: the commit identifies the code only if all of it was committed.
- A run's fingerprint hashes every input that determines model outputs: the condition ID, dataset and manifest checksums, schedule, prompt version, model (including quantization), decoding and budgets. A resume with different inputs raises.
- Randomness has separate, recorded seeds: `generation_seed` in the inference config, from which sampling derives one seed per request so sampled output doesn't depend on batching or resume, and `BOOTSTRAP_SEED`, a setting of the analysis notebook saved in `settings.json`.
- Exact reproducibility across different hardware or software is not claimed.

## Scope and limitations

- The temporal metrics (stable F1, future-at-W, durability, rollback) are in the example scoring configs and are analysed. Lead time (`lead`, `lead_lines`) and survival (`survival`) are implemented in the metric registry but are not in the example configs. The retention rule behind all of these has not yet been accepted or checked on hand-labelled data, so treat their results as provisional.
- Only candidate 0 is scored (`candidate_policy: first`), and states hold a single file.
- One prompt template (`basic_diffs_v1`, completion format) and one parser (`fenced_v1`). Model backends: Hugging Face causal LMs and the CI dummy. Data parallelism only, with one model copy per device.
- Statistical inference is limited to cluster-bootstrap percentile intervals and paired differences.
- Metrics are offline text measurements of observed edits. They don't establish semantic correctness, developer intent or time saved.

## Documentation

- [`docs/project-context.md`](docs/project-context.md): research goals, requirements and metric definitions.
- [`evaluation/README.md`](evaluation/README.md): how to run, score and analyse, on Colab and locally.
- [`docs/superpowers/specs/2026-12-13-eval-pipeline-design.md`](docs/superpowers/specs/2026-12-13-eval-pipeline-design.md): the evaluation pipeline design. Code comments cite it as "design N".
- [`docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md`](docs/superpowers/specs/2026-11-29-nep-eval-iteration1-design.md): the iteration 1 design. Code comments cite its sections as "spec N".
- [`eda/README.md`](eda/README.md): the checks of the raw DECODE data, with the [findings and data-level decisions](eda/findings/consolidated_findings_and_decisions.md).
- [`data_engineering/README.md`](data_engineering/README.md): how the evaluation data is built from DECODE, and its saved runs. Its rules: [`data_engineering/protocol.md`](data_engineering/protocol.md).
- Guiding principles: [data engineering](docs/data-engineering.md), [trajectory normalization](docs/trajectory_normalization.md), [behavioral segmentation](docs/behavioral_segmentation.md) and [evaluation](docs/nep-evaluation.md).
- [`docs/llm-assisted-trajectory-analysis.md`](docs/llm-assisted-trajectory-analysis.md): the LLM-assisted trajectory analysis spec.
- [`docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md`](docs/superpowers/specs/2026-12-02-llm-trajectory-analysis-design.md): its design. Code in `src/nep_traj_analysis/` cites its sections as "design N". Running it: [`llm-trajectory-analysis/README.md`](llm-trajectory-analysis/README.md).
- [`docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md`](docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md): the design of the change-point labels that the data-engineering suite uses.
- [`docs/superpowers/specs/2026-12-14-human-labelling-design.md`](docs/superpowers/specs/2026-12-14-human-labelling-design.md): the design of the batches in which people check those labels.
- [`report/README.md`](report/README.md): the interim project report and how to build it.
- [`docs/superpowers/plans/`](docs/superpowers/plans/): implementation and restructure records.

## Contributing

See [`CONTRIBUTION.md`](CONTRIBUTION.md) for the development workflow, and [`CLAUDE.md`](CLAUDE.md) for the coding and experimental-hygiene rules that all changes follow.

## License

No license has been chosen for this repository yet.
