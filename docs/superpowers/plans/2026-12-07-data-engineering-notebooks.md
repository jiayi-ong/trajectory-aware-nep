# Plan: data-engineering notebooks (run_0002 roadmap, §5.8) + distribution and adequacy analysis

## Context

`llm-trajectory-analysis/findings/run_0002.md` §5 proposes how to clean DECODE, cut it into coherent sub-segments with change-point detection, and cluster those segments into types for stratified evaluation. Its §5.8 roadmap lists 7 exploratory notebooks. The † numbers it relies on come from one-off checks that are not yet in any committed notebook.

This work builds those notebooks in `data_engineering/notebooks/`, one at a time. Each one is run in full, its outputs are read, and the interpretation is written into the notebook and into a findings file. What each notebook finds shapes the next one. An added notebook `08` analyses the distributions after normalization and clustering: sparsity, adequacy for fine-tuning, and sample sizes for stratified evaluation.

**User decisions so far**
- Run all the notebooks and report at the end, with explainability and parsimony as the priority.
- Training setting: fine-tune on an N-snapshot context window to predict the snapshot H steps ahead.
- Dependencies: optional extras in `pyproject.toml` (a notebook runner now; tree-sitter only if notebook 02 shows it is worth it).

**Assistant knowledge:** `nep_traj_analysis` already loads, validates and orders the rows (`decode.load_dataset`, `decode.order_rows`) and computes per-group measures (`measures.transition_table`). Streams, sessions, edit location, the near-return margin, change-point segmentation and k-medoids exist only as prose in run_0002.md. `src/nep_data/` is empty.

## When to split (answer to the user's question)

It is partly like fitting a scaler, and partly not. Each normalization step falls into one of three kinds:

1. **Fixed rules applied to one developer's data at a time.** These are: removing repeats by edit ID, joining groups into streams, collapsing exact repeats, formatting equivalence and parser flags. They learn nothing from other developers, like a fixed function, so applying them to any split leaks nothing.
2. **Parameters fitted on the dataset.** These are: the session gap threshold (KDE valley), the segmentation weights β, λ and the logistic coefficients, the descriptor percentile tables, and the medoids and K. These *are* like the scaler: **fit on train, freeze, then apply to validation and test.**
3. **Where it is unlike a scaler.** Normalization does not only transform inputs. It *defines the examples and the targets*: what the "next state" is, which windows exist, and which stratum an anchor falls in. This has three consequences:
   - **Within-trajectory leakage, whatever the split.** A segmentation computed on the whole session uses snapshots after the anchor. If it chooses the context window, the input carries information about the target. So context selection must use the causal (prefix-only) segmentation, which is Rule 2 of run_0002 §5.2.
   - **Population shift.** Keeping only windows whose target lies in the same segment removes the anchors just before a context switch, which are the hard cases. That is a declared change of population, not leakage, but it must be stated.
   - **Comparing normalization variants by model score** needs one common evaluation population, defined on deduplicated stream snapshots. Otherwise each variant is scored on a different test set.

**So the split comes first.** The split unit, the developer, is untouched by every normalization step: all of them act within one developer's data and never move data between developers. A seeded, developer-disjoint 80/10/10 split (the paper's proportions) can therefore be fixed in notebook 01 from raw data, and every later variant inherits it through `user_id`. The variants change how many examples each split has, never which developer is in which split.

**Caveats**
- The run_0002 choices (for example, the overnight valley) already looked at all the data. Notebook 01 refits the valley on train and reports how far it moves.
- The test split is touched only to apply frozen transforms and to count. Agreement with the LLM labels on test groups is computed once, in notebook 05, after the parameters are frozen.

## Notebook order (one change to the roadmap)

The roadmap puts formatting (02) before parsing (03). But `fmt_layout` needs the language family, and `fmt_tokens` needs the tree-sitter tokens that 03 decides on. So **parsing moves to 02 and formatting to 03.**

| # | Notebook | Main question | Inputs → interim outputs (`outputs/data_engineering/NN_*/`, gitignored) |
|---|---|---|---|
| 01 | `01_trajectory_units` | What are the true units? Streams, the developer split, sessions | raw Parquet → `observations.parquet` (one row per edit ID, with its stream, user, split and session), `group_stream_map.parquet`, `exploration_subset.parquet` |
| 02 | `02_parsing_and_mid_edit_states` | Language family, mid-edit flags, the tree-sitter decision, an audit of capture errors | 01 → `parse_flags.parquet` (per distinct text) |
| 03 | `03_redundancy_and_formatting` | Exact repeats; `fmt_layout` against `fmt_tokens`, per language; agreement with the model | 01, 02 → `collapse_map.parquet` |
| 04 | `04_boundary_features_v2` | Reproduce the † features on streams with stream-level CIs (location jump, within-session rank, near-return margin) | 01–03 → `transition_features.parquet` |
| 05 | `05_changepoint_segmentation` | Baseline ladder → full penalized model (exact DP); causal revision rate; collapsing the short off-protocol pairs (§4.4) | 04 + LLM labels → `segments.parquet` |
| 06 | `06_segment_typology` | Gower + PAM/CLARA, the choice of K, stability, the clusterability guard (or the rule-based fallback) | 05 → `segment_types.parquet`, frozen percentile tables and medoids |
| 07 | `07_horizons` | Snapshots, time or line work as the horizon axis; whether near returns survive resampling | 04–05 |
| 08 | `08_distributions_and_adequacy` | The funnel from raw rows to segments; strata sparsity; (N, H) training windows; evaluation sample sizes | 01–07 |

**Per-notebook highlights** (each follows the matching subsection of run_0002 §5, and the run_0002 numbers are reproduced as checks)
- **01**
  - Remove repeats → union-find streams → the 83 redaction conflicts (the more redacted copy kept, the choice recorded).
  - Developer-disjoint split, stratified by bins of rows per user.
  - Stratified exploration subset: streams from **train**, stratified by stream length, with inclusion probabilities recorded.
  - KDE valley of log10 gaps fitted on train, with bandwidth sensitivity and the 1/5/8 h comparison.
  - Continuation links (same user, short gap, similarity ≥ 0.9), reported as links and not merged.
  - Off-protocol gaps under 10 s, and ties, flagged.
- **02**
  - tree-sitter (Python, JS and TS grammars) against a lexical bracket-and-string fallback:
    - language family = the grammar with the fewest error nodes per line, checked against the published 75/25 Python vs JS/TS split;
    - mid-edit = an error near the latest edit;
    - agreement with `incomplete_edit`.
  - tree-sitter is adopted only if it beats the fallback.
  - Claude reads about 50 language cases and 15 `suspected_truncation` cases from a gitignored audit file. Only verdict counts are committed, labelled "checked by Claude, not a human".
- **03**
  - Comments count as **content** by default (my call: for next-edit prediction they are text to predict). The variant that ignores comments is reported beside it.
  - Pooled run_0001+0002 labels (about 537 changed transitions, 38 formatting-only), per language, with each disagreement counted by type.
  - Collapse a snapshot only if it is not part of a near return.
- **05**
  - Objective (run_0002 §5.4): $\min_\tau \sum_S \lambda C(S) - \sum_k s(\tau_k) + \beta K$.
  - Baselines in order: session cuts only → thresholded logistic → change-in-median with a BIC-type penalty → the full model.
  - Pk, WindowDiff and boundary F1 with ±1 tolerance, where each label applies to an interval of stream steps.
  - β and λ chosen by leave-one-stream-out CV on the train+validation labelled groups.
  - Test-group agreement reported once.
- **06**
  - Fitted on train segments; validation and test segments are assigned with the frozen tables.
  - Checks: concentration by user, Cramér's V of type against language, and NMI against the LLM tags (external check only, never used to fit).
- **08**
  - (a) The funnel and length distributions after normalization.
  - (b) Strata (type × language × split): counts, streams and users per stratum, the share of strata below the thresholds, and the share from the top 10 users.
  - (c) **Training adequacy** for N ∈ {1,2,4,8} and H ∈ {1,2,4,8}:
    - window count per stratum and split, with the unit being stream, session, or a target in the same segment (to show what normalization costs in examples);
    - characters and approximate tokens per window, and the share that fits context budgets of {4k, 8k, 16k, 32k} tokens;
    - compared with the paper's roughly 19k training pairs (D).
  - (d) **Evaluation sample sizes**:
    - $n = z^2 p(1-p)/e^2 \cdot \text{deff}$, with $\text{deff} = 1+(\bar m-1)\rho$;
    - ρ estimated per stratum from a computable stand-in measure: the no-change baseline's line Jaccard and exact match on the next state (metrics 1 and 2);
    - the half-width achievable with the test anchors available;
    - eligibility for the temporal metrics 6, 7 and 9 per stratum.

## Conventions used in every notebook

- **Cell pattern**
  - A header in markdown: the question, the inputs and outputs, and the link to `docs/project-context.md`.
  - Then for each step: markdown with *what / why / formula* (LaTeX), then one focused code cell (one table or one figure), then a "What we see" markdown cell written **after** the run, with the actual numbers, saying what was observed separately from what it is taken to mean.
  - The user asked for interpretation inside the notebooks, which overrides the report-notebook rule of "interpretation only in findings".
- **No monolithic functions and no classes in notebooks.** Pandas steps stay inline.
- **When code moves to `src/nep_data/`.** Only algorithmic kernels that need correctness tests, or code used by two or more notebooks, move there as small pure functions with Google docstrings that cite their equation. Each has unit tests, with brute-force checks for the DP and PAM. Planned modules:
  - `units.py`: union-find streams, the label → stream-interval map;
  - `gaps.py`: the KDE valley;
  - `features.py`: edit location, near-return margin, within-session rank;
  - `segmentation.py`: the exact DP, Pk, WindowDiff;
  - `clustering.py`: Gower, PAM, CLARA;
  - `config.py`.
- **Reuse, not rewrite.** Code is reused from:
  - `nep_traj_analysis`: `decode.load_dataset`, `order_rows`, `measures.char_similarity`, `lines_removed_added`, `discrimination.auc`, `fit_logistic`, `leave_one_cluster_out`, `run_files.assert_aggregate_only` and `read_csv`;
  - `nep_eval`: `analysis.bootstrap.draw_resamples` and `cluster_bootstrap`, `diffs.split_lines` and `line_work`, `provenance.collect_provenance`, `config.load_config`.
- **One config.** `data_engineering/configs/notebooks.yaml` is loaded into frozen dataclasses (`src/nep_data/config.py`) through `nep_eval.config.load_config`, which refuses unknown keys. It holds:
  - repo-relative paths;
  - separately named seeds: `split_seed`, `subset_seed`, `bootstrap_seed`, `clara_seed`;
  - split proportions, bootstrap settings, `full_run_budget_s`;
  - one section per notebook, added as each notebook is written.
- **Provenance.** Each interim folder gets a `provenance.json` containing `collect_provenance`, the config section, the dataset version and the SHA-256 of each input. The next notebook checks the dataset version before it reads.
- **Subset, then extrapolate** (the user's request). For any expensive or exploratory step:
  - run it on the stratified train subset, timing it and measuring peak RSS;
  - fit a cost model (time ∝ Σn² or Σ characters) and predict the full-data cost;
  - run on the full data if the prediction is within `full_run_budget_s`, and compare predicted with actual cost;
  - otherwise report Horvitz–Thompson weighted estimates with stream-bootstrap CIs.
- **Aggregates only in saved outputs and CSVs:** no code text and no raw user IDs (users appear as ranks). Before each commit, a scratch script searches the notebook JSON for every `user_id` and edit-ID value and for long substrings of code text.
- **Findings and results.**
  - `data_engineering/findings/NN_<topic>.md` with the 5 sections of `eda/README.md`, marking sources [P] and †, as run_0002.md does.
  - `data_engineering/results/NN_<topic>_<table>.csv` for aggregate tables.

## Step 0: permissions requested upfront (the user will be away for hours)

These allow rules go into the worktree's `.claude/settings.local.json`, which is gitignored and local to this machine. They are set through the `update-config` skill, before anything else, while the user is still present. Every rule is scoped to this worktree, the scratchpad or the memory folder where possible:

- **Files:** `Edit`, `Write` and `NotebookEdit` on `…/feat-jiayi-data-engineering/**`; `Edit` and `Write` on the session scratchpad and on the project memory folder.
- **Python / uv:** `Bash(uv sync:*)`, `Bash(uv lock:*)`, `Bash(uv run:*)`, `Bash(.venv/Scripts/python.exe:*)`.
- **Git, local only, never push:** `Bash(git status:*)`, `Bash(git diff:*)`, `Bash(git log:*)`, `Bash(git add:*)`, `Bash(git commit:*)`, `Bash(git rev-parse:*)`, `Bash(git show:*)`.
- **Read-only shell:** `Bash(ls:*)`, `Bash(cat:*)`, `Bash(head:*)`, `Bash(tail:*)`, `Bash(wc:*)`, `Bash(grep:*)`, `Bash(find:*)`, `Bash(du:*)`, `Bash(cp:*)`, `Bash(mkdir:*)`.
- **One-off, done immediately while the user is present:** two `cmd //c mklink /J` directory junctions (`data` and `outputs`).

No push, no `rm -rf` and no paid API calls are allowed or needed.

## Setup (before notebook 01)

1. In the worktree, create directory junctions `data` and `outputs` pointing to the main checkout. Both are already gitignored. This keeps config paths repo-relative.
2. In `pyproject.toml`, add the extra `notebooks = ["ipykernel", "nbclient"]`. Re-sync with `--link-mode=copy --cache-dir <scratch>`, the workaround for the OneDrive-linked uv cache. The `parsing` extra (tree-sitter + 3 grammars) is added in 02 only if adopted, and `--extra parsing` is then added to CI if `src/nep_data` needs it.
3. Copy (not move) `eda/findings/decode_prior_knowledge.md` from the main checkout, since run_0002.md and the new findings cite it. It is the user's uncommitted file, so it is committed as-is in its own commit.
4. Save this plan as `docs/superpowers/plans/2026-12-07-data-engineering-notebooks.md`.

## Execution loop per notebook

1. Write the unit tests for any new `src/nep_data` functions, then the functions themselves, and run `uv run pytest`.
2. Write the cells.
3. Run with `uv run --extra notebooks jupyter-execute --inplace data_engineering/notebooks/NN_*.ipynb`, read every output, and fix what is wrong.
4. Write the "What we see" cells and re-run from a fresh kernel.
5. Write the findings and results CSVs.
6. Run the aggregates-only check.
7. Commit on `feat/jiayi/data-engineering` (no push) as `docs(data-engineering): add NN_<topic> notebook and findings` and `feat(data-engineering): …` for `src/nep_data` code.

## Verification

- `uv run pytest -m "not hf and not llm"`: the existing 405 tests plus the new `nep_data` tests pass, including brute-force checks of the DP and PAM, union-find on overlapping groups, the KDE valley on a synthetic two-peaked sample, and location and margin on hand-built diffs.
- Each notebook runs top to bottom from a fresh kernel with `jupyter-execute`.
- Notebook 01 reproduces the run_0002 † counts (37,740 edit IDs, 3,546 streams, 7,422 overlapping pairs, 9,057 shared IDs, 83 redaction conflicts). Notebook 04 reproduces the AUCs within their CIs. Any difference is explained in the findings.
- Invariants are asserted in cells:
  - every observation is in exactly one stream and one split;
  - no user is in two splits;
  - the collapse maps are complete and invertible back to raw rows;
  - segments tile each session.
- The aggregates-only check passes before every commit.

## Out of scope (flagged)

- The stable pipeline: `scripts/`, a `configs/` run and JSONL export to `data/processed/` for `nep_eval.data`. That comes once the methods are stable.
- The replicate LLM run for label reliability (it costs money; decision 3 in run_0002 §5.9).
- Code embeddings and semantic similarity.
- Pairing outcomes with snapshots.
- Training any model. 08 only counts what fine-tuning would have available.
- The optional context linking (§5.5) runs only if 05 leaves time and budget; otherwise it is flagged as not done.

## Reported back at the end

A summary of each notebook's main observations, the decisions I made (each marked as my call), the open researcher decisions (comment-only formatting, tree-sitter if it is marginal, the segmentation and K choices), and the actual test and runtime results.
