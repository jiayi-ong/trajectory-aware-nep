# Metric assessment

This area tests the **metrics themselves** before they are used to score real next-edit prediction (NEP) models. For each of the 20 candidate metrics in [`docs/metric-definitions.md`](../docs/metric-definitions.md), it asks whether the metric:

- measures what it claims;
- ignores what it should ignore;
- cannot be won by a trivial strategy;
- handles short traces and missing outputs honestly;
- can be estimated from about 114 developers;
- changes how models compare, compared with immediate next-edit accuracy, and for the right reason.

The last point is the research question, *does measuring persistence change how models compare?*, asked of the metrics. The grounding is [`docs/nep-evaluation.md`](../docs/nep-evaluation.md).

The metric set chosen for the first report is in [`decisions/2026-12-20-report-metric-set.md`](decisions/2026-12-20-report-metric-set.md).

Notebooks 00 to 11 run on **simulated** trajectories, where the true answer is known by construction. Notebook 12 checks the chosen metrics on real DECODE trajectories from the training and validation splits. No notebook reads the test split. How the simulator works, how to configure it, and what it cannot represent are in [`docs/simulation.md`](../docs/simulation.md). Every verdict of notebooks 00 to 11 is therefore conditional on the simulator's generative model. The verdicts are evidence for choosing and interpreting metrics; the effects they point to still need to be checked on DECODE.

## Layout

| Folder | Contents |
|---|---|
| `configs/` | `base.yaml` (shared settings) and `scenarios.yaml` (named developer-behaviour presets). |
| `notebooks/` | `NN_<topic>.ipynb`: one property per notebook, committed with its outputs. |
| `results/NN_<topic>/` | `summary.csv` (shared format, below), the notebook's own tables, `resolved_config.yaml` and `provenance.json`. Raw evidence tables go to `raw/`, which is gitignored: the seed, the config and the commit regenerate them exactly. |
| `findings/` | `NN_<topic>.md`: the written findings of the notebook with the same prefix. |
| `decisions/` | Dated records of what was decided from the findings. |

## Notebooks

| Notebook | Property | Question | nep-evaluation |
|---|---|---|---|
| `00_simulator_check` | (P0) | Is the simulator reproducible, and calibrated to DECODE's published shape? | 3 |
| `01_P1_definitions` | P1 definitions | Does every metric give the hand-computed value on 35 edge cases? | 6, 7.7, 14 |
| `02_P2_construct_validity` | P2 construct validity | Does each metric separate policies that differ in its construct, in the declared direction? | 4 |
| `03_P3_sensitivity` | P3 sensitivity | Does it respond to a graded change in skill, monotonically, and stay blind to changes it should ignore? | 4 |
| `04_P4_nuisance` | P4 nuisance invariance | Is it unchanged by unrelated code, shifted line numbers and unrelated later edits? | 4, 5 |
| `05_P5_degenerate` | P5 degenerate strategies, missing outputs | Can a do-nothing or over-editing strategy beat a skilled model? Do missing outputs, when they are the wrong ones, flatter it? | 6, 11 |
| `06_P6_horizon` | P6 horizon and censoring | Does it behave sensibly as the horizon grows? Does it handle short traces and conditional populations honestly? Does the way traces end bias it? | 7.4–7.7 |
| `07_P7_capture` | P7 capture and clock | Does it depend on how often snapshots were captured? | 3, 11 |
| `08_P8_retention_alignment` | P8 retention alignment | Does the text rule `retention_v1` agree with the latent truth? | 7.3, 14 |
| `09_P9_estimability` | P9 estimability | Are its cluster-bootstrap intervals honest at 114 developers? How large is its design effect, and how much power does it have? | 3, 9, 13 |
| `10_P10_persistence_rankings` | P10 persistence and rankings | Does it rank models differently from joint edit F1, and for the right reason? Which metrics duplicate each other? | 9 |
| `11_scorecard` | all | Collects every verdict into a metric × property table. | |
| `12_report_metrics_on_decode` | (report) | Do the chosen metrics have support on real trajectories, how often do real edits last, and is the claim's interval honest at 45 developers? | 3, 7.2, 13 |

## Running

Run each notebook from a fresh kernel, in order. Notebook 11 reads the results of the others:

```
PYTHONUTF8=1 uv run --with nbclient --with ipykernel jupyter-execute --inplace metric-assessment/notebooks/NN_<topic>.ipynb
```

`PYTHONUTF8=1` is needed on Windows; without it, non-ASCII characters in the output are garbled. Runtimes were measured on a laptop with two or three notebooks running at once:

| Notebook | Runtime |
|---|---|
| 00, 01, 11 | under 1 minute |
| 12 | about 2 minutes |
| 08 | 1–2 minutes |
| 04, 05, 07 | 3–6 minutes |
| 03, 06 | 8–9 minutes |
| 02, 09 | about 11 minutes |
| 10 | about 25 minutes |

**Rules set with results in view.** Most decision rules were declared before a notebook first ran. The exceptions say so where they apply:

- 03: a follow-up population check, *added after the first run*, investigates a result the declared rules did not anticipate;
- 06: the censoring rules were set with an exploratory run of the same mechanisms in view;
- 10: the expected signs were written with the results of notebooks 02–09 in view.

## Configuration

The first code cells of each notebook are:

1. `CONFIG`: the path to `configs/base.yaml`.
2. `OVERRIDES`: the notebook's changes to it. These are the metrics, scenarios, policies, number of developers, bootstrap replicates and `extra`, which holds the notebook's own doses and margins.

`load_config` refuses an unknown key, so a typo cannot silently fall back to a default. `start_run` then seeds the global generators and saves the merged settings as `resolved_config.yaml`, with `provenance.json` (git commit, package versions, platform, time).

**Randomness.** Every random draw comes from `SeedSequence(seed, spawn_key=(stream, ...))` (`nep_assess.simulation.seeding`). The streams are kept separate:

- data;
- code;
- model;
- transform;
- bootstrap.

So:

- Any trajectory can be regenerated alone.
- Policies compared in one notebook see identical trajectories. Their comparisons are paired: common random numbers.
- The dose levels of one setting share their model draws, so dose-response curves are monotone by construction.

## Summary format

Notebooks 00 to 10 each write `results/NN_<topic>/summary.csv`. Notebook 12 writes its own tables instead, so the scorecard stays about the simulated assessments. Each `summary.csv` has one row per check, with these columns:

| Column | Meaning |
|---|---|
| `metric` | registry key (`nep_eval.metrics.registry.METRICS`) |
| `property` | P0–P10 |
| `check` | what was tested; `overall` marks the notebook's per-metric verdict |
| `scenario` | the scenario preset, or `all` |
| `estimate`, `lo`, `hi` | the effect and its interval (95% unless the notebook says otherwise) |
| `verdict` | `pass`, `warn`, `fail` or `info` |
| `detail` | free text: the reason behind the verdict |

**Verdicts.** Every decision rule is written in the notebook's first markdown cell **before** it is run. Verdicts are never tuned afterwards.

- `fail`: the metric contradicts its own definition or a declared expectation.
- `warn`: a weakness to report next to the metric, or an inconclusive test.
- `pass`: as expected.
- `info`: reported without a hypothesis.

## Shared code (`src/nep_assess/`)

| Module | Contents |
|---|---|
| `config` | `AssessmentConfig`, `load_config`, `load_scenarios`, `start_run`, `save_summary` |
| `evaluate` | `run_metric(s)`: evidence table and pooled values of registry metrics; `pooled_frame` |
| `cases` | the 35 hand-built edge cases of P1 (also used by the unit tests) |
| `simulation/` | `seeding`, `codegen` (generated Python-like files), `units` (latent edit units), `developer` (scenarios, the developer process), `policies` (prediction policies and presets), `truth` (latent ground truth), `transforms` (nuisance and capture transforms), `generate` (datasets). Documented in `docs/simulation.md`. |
| `stats/` | `bootstrap` (fast cluster bootstrap for ratios of sums), `inference` (verdict rules, equivalence, Wilson, design effect, power), `compare` (replicates on shared developer weights, for paired differences) |
| `plotting` | the shared figure style |

The metrics are in `src/nep_eval/metrics/` (`registry.py` lists all 20), and the retention rule is in `src/nep_eval/retention.py`. Tests are in `tests/unit/` (`test_simulation.py`, `test_assess_stats.py`, `test_cases.py`, `test_metric*.py`).

## Findings files

Each `findings/NN_<topic>.md` keeps what was observed separate from what it is taken to mean:

1. **Question**
2. **Data**: scenarios, policies, sizes and seed.
3. **Observations**: the numbers.
4. **Interpretation**: what we think they mean, and how sure we are.
5. **Implications**: for choosing, reporting or changing the metrics.

## Rules

- No notebook reads another notebook's output, except `11_scorecard`, which only reads `summary.csv` files.
- Commit the source a notebook uses before executing it, so `provenance.json` names a commit that reproduces the run.
- A helper moves into `src/nep_assess/` only with a unit test, and only once more than one notebook needs it, or it is research logic that must be tested.
- No multiplicity correction is applied. Each verdict stands for one declared check, and a metric meets 10 to 30 checks across the notebooks. A few inconclusive results (warns) are therefore expected by chance alone. A single warn is a prompt to read the notebook, not a finding.
