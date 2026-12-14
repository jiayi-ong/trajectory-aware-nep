# Change-point labels on clean stream windows (trajectory_v2): design

Date: 2026-12-13. It builds on the formal EDA ([`eda/findings/consolidated_findings_and_decisions.md`](../../../eda/findings/consolidated_findings_and_decisions.md)) and on the v1 design ([`2026-12-02-llm-trajectory-analysis-design.md`](2026-12-02-llm-trajectory-analysis-design.md)), whose call loop, request and run files it reuses.

## 1. Intent

Data engineering (DE) trains simpler change-point detectors on LLM labels. The labels must therefore sit on the same unit DE works on, and they must come from inputs that the EDA found valid. This design changes both the unit and the inputs of the labelling.

What the EDA found about v1's inputs:
- **A group is not a complete record of its file.** A fifth of group steps hide stream states, and a quarter of groups span more than a day (EDA §4). The unit of the file's history is the **stream**.
- **The per-row outcome fields are not the group's own on shared rows** (A05.2). v1 showed them as "outcome variants".
- **y₀, the accepted completion's result, is a state of the file.** It is the request state with the completion inserted, and it is almost never the group's first snapshot (A04.8). The EDA places it in its stream (D7).
- **3.3 % of snapshots are capture defects** (D5), which look like large edits.
- **7.5 % of steps hold an AI insertion** (D8), and **2.1 % hold an anonymization flip** (D9).

## 2. Decisions made with the research owner

1. **Clean data is built once, in `nep_data`.** `nep_data.clean_streams` applies the EDA's decisions D1–D10 and writes tables that both DE and the labelling read.
2. **The model labels sampled windows** of up to 16 steps, cut from clean streams, with up to 2 context steps before them.
3. **The prompt shows the AI-insertion step labels and the anonymization flips**, which the code alone cannot reveal. It shows nothing else that is computed: no times, and none of DE's flags.
4. **The trial is a pilot on reserved developers, labelled twice**, to measure the labels' stability before any production run.

Kept from the 2026-12-11 trajectory_v2 plan:
- The input is the first state plus diffs, which is 29 % of v1's prompt characters.
- The output is change points, tags, file identity, and minimal phases and contexts.
- v1's secondary sections (links, group behavior, outcome alignment, quality flags, recommendations) are dropped.

## 3. Clean streams (`data_engineering/notebooks/01_clean_streams.ipynb`)

`src/nep_data/clean_streams.py` ports notebook 12 of the EDA, cells 2 to 5, as one function per step, and reuses the tested `nep_eda` helpers. The notebook `data_engineering/notebooks/01_clean_streams.ipynb` runs the steps one per section, so that each can be inspected. After each step it shows the counts and asserts them against the EDA's committed results. Its settings live in `data_engineering/configs/clean_streams.yaml`, with the values of the EDA notebooks. It writes six Parquet tables to `data/processed/clean_streams/`, with a provenance record (git commit, dataset version, settings).

| Table | One row per | Main columns |
|---|---|---|
| `snapshots` | raw snapshot, kept or dropped | stream place, capture columns, `dropped`, `is_accepted_request_state` (no text) |
| `events` | group | `y0_source`, `status`: inserted, stale, capture defect, unresolved (no text) |
| `streams` | stream | `developer`, `family`, `size_band`, `window_stream`, `n_snapshots`, `n_states` |
| `states` | state of a stream | `stream_id`, `pos`, `kind` (snapshot or y0), `state_key`, `text`, `time` |
| `steps` | step between consecutive states | `source_key`, `target_key`, `step_label`, `changed`, `sim`, `redaction_class`, flip counts, the 15 flags of the consolidated findings, `any_flag` |
| `developer_clusters` | developer in a cluster | `cluster_id` (notebook 03, five shared distinctive lines) |

A state's key is its `edit_completion_id`, or `y0:` followed by the group ID. A step is keyed by its two states, so labels join on (`source_key`, `target_key`).

**Parity.** The notebook's asserts require every count of EDA notebook 12, and of notebook 03's clusters, to be reproduced exactly:
- 1,261 dropped and 36,479 kept snapshots;
- 3,265 streams;
- 5,355 inserted y₀;
- 38,570 steps;
- the four step labels;
- the 15 flags on changed developer steps;
- 84 developers in 30 clusters.

## 4. Windows (`src/nep_traj_analysis/windows/`)

The v1 group pipeline is left unchanged, so its runs stay reproducible. The window subpackage reuses v1's `request`, `runner`, `prompts.load_prompt` and `run_files`.

- **Cutting.** Step k of a stream joins states k − 1 and k. Window b of a stream labels steps 16b + 1 to 16(b + 1), and shows up to 2 steps before them as context. The model labels the context steps too, but their labels are kept apart (`is_context`). Each step is labelled in at most one window. Windows with fewer than 2 labelled steps are left out.
- **Reserved developers.** A developer is reserved when SHA-256 of "seed:developer", read as a number in [0, 1), is below 0.10. Every member of a reserved developer's cluster is then reserved too. Pilot windows come only from reserved developers. The list goes to `outputs/.../<run_id>/reserved_developers.csv`.
  - **Contract with DE:** keep these developers out of the test split.
- **Strata and draw.** The strata are family (python, js_ts, unknown) × size band (< 10k, ≥ 10k characters). Up to 6 windows are drawn per stratum with one seeded generator, and each window records its inclusion probability. Windows whose prompt exceeds 120,000 characters are left out, and are counted per stratum.

## 5. The prompt (`prompts/trajectory_v2/`)

**Input.**
- The first state in full.
- Each step as v1's unified diff, with 3 context lines and the `@@` line numbers.
- A facts line, only on the steps it applies to:
  - an accepted AI completion applied in this step (seen);
  - one contained in this step but not shown (unseen);
  - one requested at the step's source that the records cannot place (possible);
  - the number of changed line pairs that differ only by anonymization.

**Never shown.** Times, gaps, ties, developer IDs, snippets, outcome variants, and every DE flag: merge-created, dissimilar, A-B-A, pause, stitch, untestable, and bridges a dropped snapshot. This extends v1's decision 7 (independent labels). The AI and anonymization facts are the one deliberate exception, chosen by the research owner, because the code alone cannot show them.

**Output.** Strict, with every field required:
- `contexts` (`context_id`, `description`);
- `phases` (`phase_id`, `context_id`, `start_snapshot`, `end_snapshot`, `intent_summary`);
- one `transitions` entry per step (`transition_id`, `rationale`, `tags`, `file_identity`, `boundary`, `confidence`);
- `uncertainties`.

**Tags.**
- From v1: `functional_addition`, `behavior_change`, `refactor`, `formatting_only`, `incomplete_edit`, `rollback`, `no_change`, `uncertain`.
- New:
  - `self_correction`: it fixes something typed in the last few steps. Reading code can separate this from a revert, which is EDA 09's open question.
  - `redaction_change`: an anonymization difference only.
- `rollback` is narrowed to undoing an earlier change of the window.
- v1's `context_switch` and `context_return` tags are dropped. They repeat the boundary and the phases, and `context_return` is derived from the phases instead.

**File identity** (`same_file`, `different_file`, `unclear`) answers the EDA's other open question: whether a dissimilar step is one rewritten file or a sibling file.

## 6. Answer checks and the label table

An answer that breaks the schema, or the checks below, is recorded as `invalid_output` and is not retried. The checks:
- one entry for each of T1 to Tn;
- phases P1 to Pk that cover S0 to Sn in order, without gaps or overlaps;
- every phase names a defined context;
- a boundary other than `none` exactly at each phase start after P1;
- `context_switch` exactly where the phase's context changes.

Which tags go together is measured, not enforced.

`labels.csv` has one row per shown step, with these columns:
- the run, window and step keys: `run_id`, `window_id`, `t`, `stream_id`, `pos`, `source_key`, `target_key`, `is_context`;
- the labels: `boundary`, `confidence`, `tags`, `file_identity`;
- the phase of the target state: `phase_id`, `context_id`, `context_return`;
- `rationale`, `prompt_sha`.

`phases.csv` and `contexts.csv` keep the rest. All three stay in the raw folder, because they hold model prose and row-level keys.

## 7. Pilot and repeat

- `run_0003` labels 29 windows of reserved developers with Opus 5.5 at high effort: 6 per stratum, and all 5 windows of the two small "unknown" strata.
- `run_0004` has the same config apart from `run_id`, so it labels the same windows with the same prompts a second time.

The review notebook measures:
- validity and cost by stratum;
- repeat agreement: boundary agreement and Cohen's kappa over three classes and as boundary versus none, tag Jaccard, and file-identity agreement, by stratum and by position in the window;
- agreement with facts of the clean streams that the model never saw:
  - exact repeats → `no_change`;
  - whitespace-only steps → `formatting_only` and `none`;
  - flip-only steps → `redaction_change`;
  - dissimilar and merge-created steps → their rates of `different_file` and `context_switch`;
  - A-B-A returns → `rollback` or `self_correction`;
  - pauses at the gap valley → their boundary rate;
- an audit of about 40 rationales against their diffs.

## 8. Limits and exclusions

- **The labels are a reference, not the truth.** Repeat agreement measures stability, and the fact checks measure plausibility. Neither measures accuracy.
- **Partial conditioning.** If DE uses the AI-step or anonymization labels as detector features, the LLM labels are partly conditioned on them. The `@@` line numbers stay, because the model needs them to place each hunk.
- **The first steps of a window have less context.** Position in the window is measured.
- **Windows of one stream are not independent.** The pilot draws at most a few per stream.
- **Not built:**
  - production labelling of all developers, which waits until the prompt is frozen;
  - DE's split;
  - re-redaction, which is a privacy decision;
  - synthesis, pool and report stages for windows;
  - API-side schema enforcement and prompt caching.
