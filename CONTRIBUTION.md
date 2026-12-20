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
uv sync --extra test --extra llm --extra parsing --extra hf   # also install torch and transformers
uv run pytest -m "not hf"             # the CI suite; it must pass before you open a pull request
```

The project targets Python 3.11 (`requires-python = ">=3.11,<3.12"`). Add dependencies in `pyproject.toml` and commit the updated `uv.lock`. Packages needed only by the model backend go in the `hf` extra, because scoring, analysis and tests must run without torch.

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
| `notebooks/` | Evaluation orchestration and display only, one notebook per stage. No methodology is defined here. |
| `configs/` | YAML configs. `configs/<stage>/example.yaml` are commented templates; `configs/ci/` drive the fixture. |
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
- **Version every rule change.** Changing the output parser, the diff and block policy or the match credit means a new name for the matching constant: `PARSER_VERSION` in `parsing.py`, `DIFF_VERSION` in `diffs.py` or `MATCH_VERSION` in `matching.py`. Keep the old name's behaviour reproducible, or record that it was retired. These versions go into `provenance.json`, and analysis refuses to compare conditions whose versions differ.
- **New prompt formats get a new name.** Register a new template in `PROMPTS` in `prompts.py`. Don't change an existing one, because its name and version are part of every run fingerprint.
- **Keep failures visible.** A metric must declare its eligible population and return `unavailable` (with a reason) or `censored` instead of crashing, guessing or dropping rows.
- **Pool from counts.** Pooled metrics are recomputed from summed counts, including inside bootstrap replicates. Macro means are labelled as such.
- **Isolate experimental arms.** Arms may differ only in their intended independent variable, and they share all processing code.
- **Never leak targets.** Prompt rendering may only receive the trajectory up to the anchor.
- **Never overwrite saved results.** Inference appends; scoring and analysis write new directories.

Record each methodological decision in the design spec or a plan document. Label exploratory changes made after looking at results as exploratory.

## Common extensions

- **A metric.**
  - Add a module under `src/nep_eval/metrics/` with a per-example function and a pooled function that takes the examples table.
  - Add its evidence columns in `scoring/columns.py` and `scoring/rows.py`.
  - Register a `MetricSpec` with its population (`scheduled` or `valid`) in `analysis/specs.py`.
  - Extend the fixture and the hand-derived expected values (see [Tests](#tests)).
- **A model backend.** Implement the `Generator` protocol from `generators/base.py`, add a branch to `build_generator` in `generators/__init__.py`, and import heavy dependencies lazily inside the backend's own module.
- **An analysis step.** Write a small function in the matching `analysis/` module, unit-test it, and call it from its own cell in `notebooks/03_analysis.ipynb`.

## Tests

- **Every change to `src/` needs tests.** Put each unit test in the matching `tests/unit/test_<module>.py`.
- **Expected values come from outside the code under test.** Derive them by hand or from first principles, never by calling the function being tested. The end-to-end values live in `tests/fixtures/expected_scores.yaml`. Each one is explained in `tests/fixtures/expected_scores_derivation.md`.
- **A new or changed metric extends the fixture.** Add the cases it needs, including eligibility, undefined denominators and censoring, and add the hand-derived per-example counts and pooled values to both fixture files.
- **The CI suite stays small and CPU-only.** It runs without a GPU, model downloads or a real dataset. Mark tests that need torch or a download with `@pytest.mark.hf`, so CI skips them.
- **Run each new or changed test file on its own,** then the full suite: `uv run pytest -m "not hf"`.

## Notebooks

- A notebook must run top to bottom from a fresh kernel, with no hidden state and no dependence on another notebook in the same session. It may only rely on files that earlier stages wrote.
- Keep the platform-setup cell (Colab, Kaggle) separate from the experiment cells.
- Notebooks are committed with their outputs. Before committing an evaluation notebook in `notebooks/`, re-run it in order on the CI fixture, so the saved outputs match the code:
  ```bash
  uv run --with nbclient --with ipykernel jupyter-execute --inplace notebooks/01_inference.ipynb
  ```
  Then run 02 and 03 the same way, in that order.
- Notebooks in `eda/`, `data_engineering/` and `llm-trajectory-analysis/` run on real data, so they can't be re-run on the fixture. Re-run them top to bottom before committing, and check that their saved outputs show aggregates only: no code text and no raw developer or user IDs.

## Data and outputs

- Don't commit datasets, model weights, credentials or generated outputs. Every config's `output_root` must sit under a folder listed in `.gitignore` (`outputs/` or `out/`). `test_output_roots_are_gitignored` enforces this.
- Raw and processed datasets live in `data/` (`data/raw/`, `data/processed/`), which is gitignored.
- The only data in the repository is the small simulated fixture under `tests/`, plus small result files in `eda/results/`, `data_engineering/` (`results/` and the saved `runs/`) and `llm-trajectory-analysis/results/`. These hold counts, distributions and summary statistics only, apart from the [exceptions of `llm-trajectory-analysis/`](llm-trajectory-analysis/README.md#files-and-what-may-be-committed). None holds code text or raw developer or user IDs.
- Seed every source of randomness explicitly through config (`generation_seed`, `bootstrap_seed`), and keep data, generation and resampling randomness separate.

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

- [ ] `uv run pytest -m "not hf"` passes. If you touched the Hugging Face backend, `uv run pytest -m hf` passes too.
- [ ] `ruff check --select F` reports nothing.
- [ ] New or changed behaviour has tests, and their expected values were derived independently.
- [ ] Any changed parser, diff, match or prompt rule has a new version name.
- [ ] Changed notebooks were re-run in order on the fixture.
- [ ] No data, outputs, weights or secrets are committed.
- [ ] The description summarizes the changes, decisions, assumptions, test results and exclusions.
