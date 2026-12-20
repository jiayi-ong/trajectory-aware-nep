# Reviewed label batches: design

Date: 2026-12-14, updated 2026-12-19. Status: approved. How to run it: [`llm-trajectory-analysis/README.md`](../../../llm-trajectory-analysis/README.md).

## 1. Intent

The window labels of `trajectory_v3` are stable across repeat runs, but nothing yet compares them with people. Data engineering therefore trains on labels that people have not checked. A **batch** fixes this for a sample of steps: an LLM run and several people label the same steps by the same rules, and one final label per step comes out, or the batch is rejected.

**Requirements, set by the research owner:**
- At least 100 good labels in the first batch, from 1 LLM run and 5 people, with v3's questions unchanged.
- Two controls: each labeller labels X % of the sample, or at most a fixed number of steps, and each step gets at least N labels.
- Settings that cannot all hold are refused before any page is made.
- A seeded, automatic assignment, and a separate page per person with one common export format.
- People can skip a step, and skips are exported.
- Reconciling the labels is separate from gathering them, and can be extended on its own.
- A notebook controls the reconciliation, shows the statistics, and lets a reader inspect single labels and their code.
- One config holds the batch size, the labellers, the assignment and the rules.

**Also decided:** people never see a model label. It would anchor them, and their agreement with the model would then say nothing about its accuracy.

**Out of scope:** a server or uploads, discussion rounds, weighting people by skill, confidence as a weight, free-text answers, and adding steps to a finished batch.

## 2. The sample (`human/draw.py`)

The frame is every step that the LLM runs labelled. Context steps are left out.

1. Shuffle the windows of each stratum (language family and file size) with the seed.
2. Take the first k windows of every stratum, for the smallest k that gives at least `sample.min_steps` steps.
3. Shuffle the drawn windows, and number their steps H001, H002, ... window by window.

**Why whole windows:**
- A step can only be judged by reading its window from the start, so labelling one more step of the same window costs little.
- The share of cuts stays the natural one, so data engineering's per-window weights remain valid. Drawing steps by their LLM label would break this.

A window's `inclusion_prob` is its chance to be in the run, times the share of its stratum's labelled windows drawn here.

## 3. The assignment (`human/assign.py`)

X is a share of the batch (`human_share`) or a number of steps per person (`human_steps`). Exactly one of them is set. A number becomes the share `human_steps` / steps once the batch is drawn.

The rule `whole_windows`:
1. Give each labeller a quota: share × steps in the batch.
2. Take the windows from the longest to the shortest, and give each to the N labellers with the most quota left. The seed breaks ties.
3. Give the remaining quota to the windows with the fewest labellers, as long as the window fits.

N holds for every step, and X to within one window. Only step 2 can go over a quota, when no labeller has room. Each person gets their own seeded order of windows, so that learning or tiring does not fall on the same steps for everyone.

**Can the settings all hold?** S steps need N × S labels. R LLM runs give `llm_share` × S each, and P people give `human_steps` each, so

S ≤ P × `human_steps` / (N − R × `llm_share`).

With shares instead, the size does not matter: the labels per step, averaged over the batch, are the sum of the shares, so the shares must add up to at least N.
- **Loading the config** (`human/config.py`) refuses a `min_steps` above this limit or shares below N, and names the value that works. It also refuses an N that leaves a step with fewer than `min_human_votes` people.
- **After the draw** (`human/feasibility.py`), notebook 1 checks the real batch. Whole windows can overshoot `min_steps`, and they may not divide into `human_steps`. The notebook stops on a broken limit. A target above the number of steps is only reported.
- **The rule does not search every deal.** On 250 simulated batches, its largest load was the smallest possible one in 207, and 1 step above it in 39. If only the load of one person is over, another seed may therefore work.

**`v3_b1`:** 141 steps in 16 windows; LLM share 1.0, share per person 0.6, N = 4. Each person labels 84 or 85 steps in 9 to 12 windows, and each pair of people shares 28 to 61 steps. The LLM labels everything because its labels already exist, which gives every step a comparison with people at no cost.

**`v3_light`:** 60 steps in 8 windows; at most 30 steps per person, N = 3. Each person labels 28 or 29 steps. 3 labels per step means the LLM and two people. Three people per step would need 38 steps from each of the five for the same 60 steps.

## 4. The pages (`human/sheet.py`, `human/sheet_template.html`)

- **Same input and rules as the LLM.** The page is built with the functions that render the prompt, and the notebook checks each rebuilt prompt against the saved one, byte for byte. The rules are the prompt's own text, and the form's fields are the enums of its schema. Nothing is written by hand for one prompt version.
- **One addition:** the full file before and after each step, with the changed lines marked. The prompt asks the model to rebuild these states from the diffs, which a person cannot do by eye.
- **One page per person,** with their code and only their windows. The browser storage key includes the code, so two pages in one browser never mix.
- **Two checkboxes:** "Skip this step", and "The written rules do not settle this step". `unclear` is a judgement about the code; a skip is no judgement.
- **Blind:** no labels, strata or window IDs. The key that maps items to steps is in a separate folder.
- **Sheet ID:** the batch name and a hash of the items, the prompt and the assignment. Every export carries it. The notebook does not overwrite a folder that holds another sheet ID. Pages hold no timestamp, so a rebuild gives the same bytes.

**Export format:** `{format: "human_labels_v2", sheet_id, labeller, exported_utc, fields, items: [{item_id, <field>: value or "", skipped, rules_do_not_settle}]}`.

## 5. Collecting (`human/responses.py`, `human/collect.py`)

The files are collected by hand, one per person. A file is refused if its format, sheet ID, code, fields, items or values do not fit the batch, or if two files carry the same code.

Each assigned step gets a status: `labelled` (every field answered), `skipped`, `incomplete` or `not answered`. Only `labelled` steps count. For a person listed in `collect.skipped`, who did not take part, every step is `skipped`, and a file from them is refused.

**Rounds.** One collection of answers and its reconciliation is a round, named `<batch>_r<round>`. The batch's folders hold what was sent and what came back. The round's folders hold everything made from it, so a later round never replaces an earlier result. `metadata.yaml` records the round's config, and the notebooks refuse to go on with other settings or other answers under the same round.

**Checks on the answers.** Notebook 2 counts, per labeller, the answers that can be wrong without any judgement: `no_text_change` on a step whose text changed, another kind on a step whose text did not, an excluded edit kind whose `intent_change` is not `no`, and `unclear` with high or medium confidence. The last two use the prompt's own rule checks. The counts change no label and leave nobody out.

**`all_labels.csv` is the only link between gathering and reconciling.** It has one row per labeller and assigned step: the step's keys, stratum and inclusion probability, the labeller and its kind (`llm` or `human`), the status, the fields, `cut`, and the LLM's evidence. `cut` is derived by the prompt's own function for people and LLM alike. Any other way of gathering labels only has to write the same columns.

## 6. Reconciling (`reconcile/`)

The package imports nothing from `human/`; a test checks this.

**One label per step.** The rule `human_majority` votes on `cut` directly, because that is the label data engineering trains on. The other fields are settled by the same rule, each on its own; confidence is not.

| Case | Outcome | Label |
|---|---|---|
| Fewer than `min_human_votes` people labelled the step | too few votes | none |
| At least `min_agreement` of the people agree | settled by people | theirs |
| They do not, but the share is reached once the LLM's vote joins | settled with the LLM | that label |
| Otherwise | contested | `unclear` |

`min_agreement` must be above 0.5, so that two labels can never both reach it. A good label is a settled `yes` or `no`.

**Accepting the batch.** It is accepted if Krippendorff's alpha between people on `cut` is at least `min_alpha`. Alpha corrects for chance, and it handles skips and partial overlap. The LLM plays no part in it.

**Why 0.5 and not the usual 0.667:** `yes` is rare here, which lowers alpha for the same error rate. A simulation of this batch gave:

| If each person is right on | 80 % | 85 % | 90 % |
|---|---:|---:|---:|
| Good labels that are right | 93 % | 96 % | 98 % |
| Batch accepted at 0.5 | 9 % | 62 % | 99 % |
| Batch accepted at 0.667 | 0 % | 2 % | 41 % |

Alpha is also shown with each person left out. That is a side check, read after the result, and it never decides acceptance.

The simulation takes the pilot's labels as the truth, assumes that people make mistakes independently and skip 5 % of their steps, and takes the LLM as right on 90 %. It was run once to choose the settings, and its code is not in the repository. People who share a misreading of the rules would make the real figures worse. The threshold is fixed before anyone labels.

**Expected yield** of `v3_b1`, from the same simulation: 120 to 124 good labels if all five people reply, 115 to 118 if four do, and about 80 if three do.

**`v3_light`** gives about 50 good labels if all five reply and about 35 if four do. It is accepted in 19 %, 67 % and 98 % of cases if people are right on 80 %, 85 % and 90 %. Its alpha is less certain, because it rests on 60 steps: at 85 %, 90 % of the simulated values lie between 0.39 and 0.68, against 0.44 to 0.60 for `v3_b1`.

**Round 1 of `v3_light`** had four people and gave 36 good labels, with alpha 0.365, so it was rejected: [`findings/v3_light_r1.md`](../../../llm-trajectory-analysis/findings/v3_light_r1.md).

## 7. The exports (`reconcile/export.py`)

An accepted batch writes `labels.csv` and `windows.csv` in the format of a labelling run, with the round's name as `run_id`. Data engineering's notebooks 06 to 12 use it by naming it in `LABEL_RUNS`, with no code change. Notebook 13, which saves a finished run, also copies a label run's `run_metadata.yaml`. A round has none, so notebook 13 needs a small change when the first batch is accepted.
- Settled steps carry their label.
- Contested steps carry `unclear`. Data engineering leaves them out of training, but counts them in the bounds on the cut rate. Dropping them would hide that hard steps exist.
- Steps with too few votes are left out.

**For the repository,** accepted or not: `step_labels.csv` has every labeller's `cut`, the final one and how it was settled, with the step and window numbers of the pages. People's exports are kept beside it. Neither holds dataset IDs, evidence or code. The research owner decided on 2026-12-19 to commit both, because the repository is public but people's answers cannot be made again.

## 8. Approaches considered

- **Chosen:** two small packages, one config per batch, and three notebooks joined only by files.
- **Dealing single steps** to labellers: the loads come out more even, but everyone then reads almost every window.
- **Everyone labels everything:** the most overlap, but 141 steps per person instead of 85.
- **An annotation tool** (Label Studio or a forms service): a server or cloud service would hold dataset code, diffs render poorly, and it needs more setup than one page.

## 9. Limits

- **Agreement is not accuracy.** People can agree on the same mistake.
- **LLM against people is measured on the easier steps:** only steps that people settle on their own have a label to compare with.
- **Independent fields:** each field is settled on its own, so a combination of final labels may be one that nobody gave. `cut` is the field to use.
- **The draw ignores window length:** because k depends on the windows' lengths, long windows are very slightly more likely to be in the batch than `inclusion_prob` says.
- **No exclusion between batches:** the draw cannot leave out the windows of an earlier batch. A batch on new windows needs this first.
- **Reused windows:** windows that people label here should not later test a new prompt (`sampling.exclude_runs`).
