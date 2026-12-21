# Contributing to nep_eval

Thank you for contributing. This is a research codebase: every change must keep the methodology correct, traceable and verifiable. Read this guide together with [`CLAUDE.md`](CLAUDE.md), which holds the full coding and experimental-hygiene rules. Read [`docs/project-context.md`](docs/project-context.md) for the research requirements and metric definitions.

## Contents
- [Development setup](#development-setup)
- [Workflow](#workflow)
- [Where code belongs](#where-code-belongs)
- [Coding standards](#coding-standards)
- [Changing methodology](#changing-methodology)
- [Common extensions](#common-extensions)
- [Tests](#tests)
- [Notebooks](#notebooks)
- [Data and outputs](#data-and-outputs)
- [Commit messages](#commit-messages)
- [Pull request checklist](#pull-request-checklist)

## Development setup

```bash
uv sync --extra test --extra llm --extra parsing              # CPU development: everything except the Hugging Face backend
uv sync --extra test --extra llm --extra parsing --extra hf   # also install torch, transformers and peft
uv run pytest -m "not hf and not llm and not torch"   # the CI test job; it must pass before you open a pull request
uv run pytest -m "torch and not hf"                   # the CI train job; needs the hf extra
```

The project supports Python 3.11 to 3.13 (`requires-python = ">=3.11,<3.14"`); GitHub CI runs on 3.11. Add dependencies in `pyproject.toml` and commit the updated `uv.lock`. Packages needed only by the model backend go in the `hf` extra, because scoring, analysis and tests must run without torch.

## Workflow

1. **Plan before you code.** For anything beyond a small fix, write down the plan and your assumptions about requirements, data shapes and scope first. Put larger plans under `docs/superpowers/plans/`, named `YYYY-MM-DD-<topic>.md`.
2. **Stop on ambiguity.** If a definition, dataset schema or requirement is unclear, ask the research owner instead of guessing.
3. **Branch from `dev`.** Keep each branch focused on one change, and open the pull request against `dev`.
4. **Make the smallest change that works.** Don't rename, reformat or refactor unrelated code in the same change.
5. **Verify, then summarize.** The pull request description states what changed and why, the design decisions, the assumptions, the tests you ran with their actual results, and anything left out on purpose.

## Where code belongs

| Location | Contents |
|---|---|
| `src/nep_eval/` | Reusable, tested logic: data contract, prompts, generators, inference, parsing, diffs, matching, metrics, scoring and analysis steps. |
| `src/nep_data/` | The steps of the data-engineering suite. Code moves here from data-engineering notebooks once its method is stable. |
| `src/nep_assess/` | The metric assessment: simulated developers, scenario cases, metric runs and bootstrap statistics. |
| `src/nep_train/` | Fine-tuning: example tables and labels, the training loop, the scoring plan and the comparison of the arms. |
| `evaluation/` | The evaluation pipeline: `notebooks/` (one per stage, orchestration and display only, no methodology), `configs/` (commented `example.yaml` templates and the CI configs that drive the fixture), `methods/` (statistics notes) and `analyses/` (committed analyses). See [`evaluation/README.md`](evaluation/README.md). |
| `metric-assessment/` | The assessment of the candidate metrics: `notebooks/`, `findings/`, `results/`, `configs/` and `decisions/`. See [`metric-assessment/README.md`](metric-assessment/README.md). |
| `training/` | Fine-tuning of two model families on two training targets: `notebooks/`, `configs/`, `decisions/`, `findings/` and `gcp/`. See [`training/README.md`](training/README.md). |
| `report/` | The project report: `main.tex`, the NeurIPS style file it loads and `references.bib`. See [`report/README.md`](report/README.md). |
| `tests/` | `unit/`, `integration/` and `fixtures/`. |
| `eda/` | EDA and validation of raw coding sequences: `notebooks/`, `findings/`, `results/`. Functions that two or more of its notebooks use are in `src/nep_eda/`. See [`eda/README.md`](eda/README.md). |
| `data_engineering/` | The suite that builds the evaluation data from DECODE: `protocol.md` (its rules), `notebooks/`, `findings/`, `results/`, `figures/` and `configs/`. `runs/` holds saved runs and `archive/` discontinued rounds; neither is developed further. See [`data_engineering/README.md`](data_engineering/README.md). |
| `llm-trajectory-analysis/` | LLM-assisted trajectory analysis of raw DECODE data: `configs/`, `scripts/`, `notebooks/`, `results/`, `findings/`; its package is `src/nep_traj_analysis/`. Results and notebook outputs: aggregates only, with three exceptions: a table of numeric features per transition, people's answers to the labelling pages, and the labels by step number. Its README says [what may be committed](llm-trajectory-analysis/README.md#files-and-what-may-be-committed). |
| `scripts/` | Reserved for later work. |

Inside `src/`, group files by functional area, one folder per area, as in `inference/`, `scoring/` and `analysis/`. Each file holds one focused responsibility. A helper that another module imports is public, so it has no leading underscore.

## Coding standards

The full rules are in [`CLAUDE.md`](CLAUDE.md). In short:
- **Simplicity first.** Every class, attribute and function must earn its place. Don't build speculative features or production boilerplate.
- **No monolithic functions.** Split a long process into composable steps. Exploratory or still-changing analysis stays as visible steps in a notebook until its method is stable.
- **Explicit over implicit.** No hidden state, silent fallbacks or undocumented defaults. Fail fast with `assert` or a clear exception when data violates the contract.
- **Python conventions:** PEP 8, type annotations on every signature, `pathlib` over `os.path`, and Google-style docstrings in plain English. Comments explain *why* a methodological choice was made.
- **Traceability:** cite the definition being implemented, e.g. `(spec 8.1)` or a metric number from `docs/project-context.md`.

Before you push, run `uv run --with ruff ruff check --select F src tests`. It must report no unused or undefined names.

## Changing methodology

Results stay comparable only while the scoring rules are fixed. So:
- **Version every rule change.** Changing the output parser, the diff and block policy or the match credit means a new name for the matching constant: `PARSER_VERSION` in `parsing.py`, `DIFF_VERSION` in `diffs.py` or `MATCH_VERSION` in `matching.py`. Keep the old name's behaviour reproducible, or record that it was retired. These versions, and each metric's registry `version`, go into the `identity` block of `scoring_metadata.json`, so they are part of the scoring ID. Analysis refuses to compare conditions whose versions differ.
- **New prompt formats get a new name.** Register a new template in `PROMPTS` in `prompts.py`. Don't change an existing one, because its name and version are part of every run fingerprint.
- **Keep failures visible.** A metric must declare its eligible population and return `unavailable` (with a reason) or `censored` instead of crashing, guessing or dropping rows.
- **Pool from counts.** Pooled metrics are recomputed from summed counts, including inside bootstrap replicates. Macro means are labelled as such.
- **Isolate experimental arms.** Arms may differ only in their intended independent variable, and they share all processing code.
- **Never leak targets.** Prompt rendering may only receive the trajectory up to the anchor.
- **Never overwrite saved results.** Inference appends; scoring and analysis write new directories.

Record each methodological decision in the design spec or a plan document. Label exploratory changes made after looking at results as exploratory.

## Common extensions

- **A metric.**
  - Add an evidence function and a pooled function under `src/nep_eval/metrics/`. The evidence function returns the rows of one `MetricInput`, each with the status `ok`, `censored` or `unavailable` and a reason. The pooled function turns an evidence table into named `PooledValue`s.
  - Register a `MetricDefinition` in `METRICS` in `metrics/registry.py`: its evidence and pooled functions, its `version`, its population (`scheduled` or `valid`), direction, unit, primary output and default parameters. Add its key to `DOCUMENTED_KEYS` in `tests/unit/test_metric_registry.py` and define it in `docs/metric-definitions.md`.
  - Add its censoring threshold to `MIN_FOLLOW_UP_RULES` in `analysis/flips.py`: the follow-up below which its evidence function gives a row the status `censored` (`1` if it never does). `tests/unit/test_analysis_paired.py` checks the rule against the evidence function.
  - To score it, add a `{name, key, params}` entry to a scoring config (a copy of `evaluation/configs/scoring/example.yaml`).
  - Extend the fixture and the hand-derived expected values in `tests/fixtures/expected_scores.yaml`, with each derivation in `tests/fixtures/expected_scores_derivation.md` (see [Tests](#tests)).
  - A change to an existing metric's rule gets a new `version`. Analysis refuses a scored folder whose metric version differs from the registry's.
- **A model backend.** Implement the `Generator` protocol from `generators/base.py`, add a branch to `build_generator` in `generators/__init__.py`, and import heavy dependencies lazily inside the backend's own module.
- **An analysis step.** Write a small function in the matching `analysis/` module, unit-test it, and call it from its own cell in `evaluation/notebooks/analysis_v1.ipynb`. If that notebook's results have already been committed in an analysis, its code cells are frozen: put the change in a new `analysis_v2.ipynb` (see the versioning rules in [`evaluation/README.md`](evaluation/README.md#6-versioning-rules)).

## Tests

- **Every change to `src/` needs tests.** Put each unit test in the matching `tests/unit/test_<module>.py`.
- **Expected values come from outside the code under test.** Derive them by hand or from first principles, never by calling the function being tested. The end-to-end values live in `tests/fixtures/expected_scores.yaml`. Each one is explained in `tests/fixtures/expected_scores_derivation.md`.
- **A new or changed metric extends the fixture.** Add the cases it needs, including eligibility, undefined denominators and censoring, and add the hand-derived per-example counts and pooled values to both fixture files.
- **The CI suite stays small and CPU-only.** It runs without a GPU, model downloads or a real dataset. Mark tests that need torch or a download with `@pytest.mark.hf`, so CI skips them.
- **Run each new or changed test file on its own,** then the full suite: `uv run pytest -m "not hf and not llm and not torch"`, and with the hf extra `uv run pytest -m "torch and not hf"`.

## Notebooks

- A notebook must run top to bottom from a fresh kernel, with no hidden state and no dependence on another notebook in the same session. It may only rely on files that earlier stages wrote.
- Keep the platform-setup cell (Colab, Kaggle) separate from the experiment cells.
- The templates in `evaluation/notebooks/` are committed with their outputs cleared. Their default settings point at the CI fixture and write only under `outputs/ci/`. `tests/integration/test_notebooks.py` executes them in memory and does not change the files on disk, so you need not execute the templates yourself. To run one by hand, from the repository root, and then clear its outputs before committing:
  ```bash
  uv run --with nbclient --with ipykernel jupyter-execute --inplace evaluation/notebooks/inference.ipynb
  ```
  Run `scoring_v1.ipynb` and `analysis_v1.ipynb` the same way, in that order. On Windows, set `PYTHONUTF8=1` first.
- An analysis is the exception: it is an executed copy of `analysis_v1.ipynb` in `evaluation/analyses/<analysis_id>/`, committed with its outputs. Check what may be committed in [`evaluation/README.md`](evaluation/README.md#7-what-may-be-committed).
- Notebooks in `eda/`, `data_engineering/` and `llm-trajectory-analysis/` run on real data, so they can't be re-run on the fixture. Re-run them top to bottom before committing, and check that their saved outputs show aggregates only: no code text and no raw developer or user IDs.

## Data and outputs

- Don't commit datasets, model weights, credentials or generated outputs. Template defaults write only under `outputs/ci/`, which is gitignored. Never commit `runs/`, `texts.parquet` or an executed `cases.ipynb`: they hold code. `.gitignore` ignores every folder named `runs/` or `scored/` and every `texts.parquet`, wherever they are.
- Raw and processed datasets live in `data/` (`data/raw/`, `data/processed/`), which is gitignored.
- The only data in the repository is the small simulated fixture under `tests/`, plus small result files in `eda/results/`, `data_engineering/` (`results/` and the saved `runs/`), `llm-trajectory-analysis/results/`, `metric-assessment/results/` and `training/` (`decisions/` and `findings/`). These hold counts, distributions and summary statistics only, apart from the [exceptions of `llm-trajectory-analysis/`](llm-trajectory-analysis/README.md#files-and-what-may-be-committed). None holds code text or raw developer or user IDs.
- Seed every source of randomness explicitly, through the inference config (`generation_seed`) or the analysis notebook's settings (`BOOTSTRAP_SEED`), and keep data, generation and resampling randomness separate.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/) with a scope that names the functional area:

```
<type>(<scope>): <imperative summary>

<body: what changed and why, wrapped at about 72 characters>
```

- **Types:** `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `ci`.
- **Scopes:** usually the package area, e.g. `inference`, `scoring`, `analysis`, `metrics`, `prompts`, `generators`, `pipeline`.
- **One coherent change per commit.** Each commit should pass the test suite.
- Example: `feat(analysis): add paired comparisons with exclusion counts`

## Pull request checklist

- [ ] `uv run pytest -m "not hf and not llm and not torch"` and `uv run pytest -m "torch and not hf"` pass. If you touched the Hugging Face backend, `uv run pytest -m hf` passes too.
- [ ] `ruff check --select F` reports nothing.
- [ ] New or changed behaviour has tests, and their expected values were derived independently.
- [ ] Any changed parser, diff, match or prompt rule has a new version name.
- [ ] Changed notebook templates in `evaluation/notebooks/` have their outputs cleared, and `uv run pytest -m "not hf and not llm and not torch"` (which executes them on the fixture) passes. A committed analysis was read for absolute local paths.
- [ ] No data, outputs, weights or secrets are committed.
- [ ] The description summarizes the changes, decisions, assumptions, test results and exclusions.
