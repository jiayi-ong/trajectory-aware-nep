# Human labelling of window-labelling runs: design

Date: 2026-12-14. Status: approved.

## Intent

The window labels of `trajectory_v3` are stable across repeat runs, but nothing yet measures them against people. This design adds an **optional, standard step** after any window-labelling run:
1. People label chosen steps of the run on a **blind sheet**.
2. Their raw answers are collected.
3. **Consensus rules**, which can be changed and applied again to the same answers, turn the answers into reference labels.
4. The reference labels score the model and can complete its labels.

**Key principle: keep it simple.** The form holds the minimum: enough context to label, and fixed choices that give enough data to validate, reinforce or audit the model's labels.

## Goals and non-goals

**Goals:**
- One mechanism for every use of a sheet:
  - reinforcing what the model is sure of;
  - letting people decide where it is unsure;
  - auditing everything;
  - anything in between.
- Several labellers.
- Rules for human vs human and human vs model disagreement that are simple, justifiable and configurable.
- A form that follows from the prompt version, generated deterministically after a run.
- Distribution and collection by hand.

**Non-goals:**
- a server or uploads;
- per-labeller sheets or partial overlap;
- adjudication rounds;
- weighting labellers by skill;
- free-text answers.

**Anti-goals:**
- showing people a model label, which would anchor them, so that agreement would no longer measure accuracy;
- a form whose answers need interpretation before they can be counted.

## Decisions

**Decided by the research owner:**
- **Always blind:** labellers never see a model label.
- **Fields:** every enum field of the prompt's step schema, plus one checkbox, "the written rules do not settle this step". There is no free text.
  - For v3 the fields are `edit_kind`, `file_identity`, `intent_change` and `confidence`.
- **Coverage:** every labeller labels every item of a sheet.
- **Default rule, "humans decide":** the majority of the people's answers; a tie is disputed, and `unclear` counts as a vote. The model's label is scored against the consensus, not counted as a vote.

**Design calls:**
- **The form follows from the prompt version and is never written by hand:**
  - the input comes from the render functions (`render_window`'s parts);
  - the rules come from the system prompt before its Output section, word for word;
  - the fields come from the enums of `schema.json`.

  There are no hand-written hints or warnings. Human labels stay comparable across prompt versions as long as the field names and meanings stay the same. The keys carry `source_key` and `target_key`, so the labels outlive a new way of cutting windows.
- **Strata and quotas:** the strata come from one label field of the runs (the label itself, or `both <label>` / `runs differ` for a run and its repeat). Each stratum has a quota (a number or `all`), with an optional limit of items per window.
- **A sheet has its own config,** not a section of the run config:
  - a run can have several sheets;
  - a sheet can span a run and its repeat;
  - run configs stay as they were run (annotate's resume check compares them).
- **Entry points** are two template notebooks, following `run_report.ipynb`: `human_sheet.ipynb` and `human_review.ipynb`. Each executed copy is kept as `<sheet_name>_sheet.ipynb` or `<sheet_name>_review.ipynb`.
- **Rule sets** are named in the review notebook's parameters and applied side by side.
- **Complete items only:** an item counts only when every field is answered.
- **Final labels:**
  - the consensus where people agree;
  - `unclear` where they dispute;
  - otherwise the model's label.

  A source column per field says which applies.

## Approaches considered

- **Chosen:** a small subpackage (`nep_traj_analysis.human`), one config per sheet, and two template notebooks. The sheet is one self-contained HTML page, and the exported JSON files are collected by hand.
- **A stage of `label_windows.py`, set by a section of the run config:** rejected. Run configs are frozen, a run can have several sheets, and pipelines run in notebooks.
- **An annotation tool (Label Studio or a forms service):** rejected.
  - A server or a cloud service would hold dataset code.
  - Diffs and full files render poorly.
  - It needs more setup than one page.

## Design

### Config: `llm-trajectory-analysis/configs/sheets/<sheet_name>.yaml`

The config has these fields:
- `sheet_name` and `description`;
- `runs`: one or two runs;
- `output_root`, `results_root` and `clean_streams_dir`;
- `draw`: `stratify_by`, `quotas`, `max_per_window` and `seed`.

No field has a default. The loader checks:
- that there are one or two distinct runs;
- that quotas are positive numbers or `all`;
- that `all` comes only with `max_per_window` null.

The sheet notebook also checks that every stratum name is possible for the field's options.

### Draw (`human/draw.py`)

- **Frame:** the labelled (non-context) steps that every run answered, under one prompt.
- **Order of strata:** scarce strata (those with the fewest windows) draw first.
- **Within a stratum:** a seeded shuffle, skipping windows that are at their limit.
- **Order of items:** a seeded permutation, then grouped by window and by step, so that a labeller reads each window once.
- **Item IDs:** H01, H02, ….
- **The key** records, per item, its window, step and keys, its stratum, and the stratum's frame size and number of items. These are the weights for estimates over the whole frame.

### Sheet (`human/sheet.py` and `human/sheet_template.html`)

**Page data:**
- per window, stored once and under a neutral ID (W01, …):
  - S0;
  - every step's facts lines and diff;
  - the states its targets need;
  - the changed-line marks;
- per item: its window and its target step.

**The page:**
- shows the full file before and after each target;
- keeps answers in browser storage;
- exports and imports JSON;
- requires a labeller code before export.

**The sheet ID** is the sheet name plus a hash of the key CSV and the prompt hash. The page holds no timestamp, so the same inputs give the same bytes. The sheet notebook will not overwrite a folder that holds a different sheet ID.

**The export format:** `{format: "human_labels_v1", sheet_id, labeller, exported_utc, fields, items: [{item_id, <field>: value or "", rules_do_not_settle}]}`.

### Collection (`human/responses.py`)

- **Where:** one file per labeller, in the sheet's `responses/` folder.
- **It refuses:**
  - another format or sheet;
  - a missing or repeated labeller code;
  - fields other than the sheet's;
  - unknown or repeated items;
  - values outside the options.
- **Incomplete items** are counted and dropped.

### Rules (`human/consensus.py`)

`ConsensusRule` has five fields:
- **`method`:** `majority` (more than half of the counted votes) or `unanimous`;
- **`min_votes`:** the fewest answers, abstentions included;
- **`unclear_is_vote`:** when false, `unclear` abstains; an item where everyone abstains gets `unclear`;
- **`model_votes`:** the first run's label joins the vote;
- **`counted_confidence`:** only answers with these confidence levels count.

Votes are counted per item and field. `confidence` qualifies the votes; it is not voted on. `apply_rules` gives, per item and field:
- the votes;
- the consensus;
- the status: agreed, disputed, or too few votes;
- the model's label;
- the comparison: agrees, differs, or no consensus.

`final_labels` completes the first run's labels.

### Review (`human/agreement.py` and `notebooks/human_review.ipynb`)

**Measures:**
- Cohen's kappa, (p_o − p_e) / (1 − p_e);
- pairwise agreement between raters, where each run is one more rater;
- shares with window-bootstrap intervals, optionally weighted by stratum_steps / stratum_items.

**The review notebook reports:**
1. responses per labeller;
2. human vs human agreement;
3. the outcome of each rule set, and how many labels change between rule sets;
4. each run vs the consensus, by stratum and weighted;
5. each run vs each labeller;
6. a crosstab;
7. flagged steps;
8. human answers that break the prompt's rules;
9. final labels, with v3's cut derived again.

## What is left to the builder

- Layout details of the page.
- Table formats of the review notebook.

## Amendment of 2026-12-17: assigned items

For sheets of about 100 items, labelling every item by every person is too much work. A sheet may now assign each item to a fixed number of labellers, replacing the coverage decision and the non-goal "partial overlap" for such sheets. A sheet with `assign: null` works as before, with the same sheet_id.

- **Rule (`human/assign.py`):** every group of `per_item` labellers is listed and shuffled; the items are shuffled within each stratum and dealt to the groups in turn. Every item gets `per_item` labellers, so it can have a majority. When the number of items is a multiple of the number of groups, every labeller gets the same number of items, and every pair of labellers shares the same number.
- **Chosen setting for a team of 5:** 3 labellers per item. For the same 60 items per person, this gives every item 3 votes, instead of 5 votes on half the items and 1 vote on the other half.
- **Own order:** each labeller gets a seeded order of their windows, with each window's items together in step order. This lifts the limit on item order below for assigned sheets: position effects no longer fall on the same items for everyone. The order is drawn after the assignment, so it does not change who labels which item.
- **The page** holds each code's item IDs and lists only the items of the code entered; it exports only those. Item IDs reveal no label.
- **The key** holds `assignment.csv`, and the sheet_id hashes it, so labels made under one assignment are never read as answers to another.
- **The review** refuses a file whose code is not assigned or that holds another code's items, reports each labeller's assigned and complete items, and counts the complete answers per item.

## Limits

- **Small samples:** about 10 items per stratum gives wide intervals.
- **Reused windows:** windows that people labelled during prompt development should not later test a new prompt (`sampling.exclude_runs`).
- **Item order:** on a sheet without an assignment, every labeller sees the items in the same order, so order effects are not controlled (see the amendment for assigned sheets).
- **Independent fields:** fields are counted independently, so a consensus combination may be one that no single labeller gave.
- **A voting model:** under `model_votes`, the comparison with the first run is not independent of its own labels.
