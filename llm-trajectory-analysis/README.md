# LLM-assisted trajectory labelling

This area produces **cut labels**: for each step in a file's editing history, did the developer start working on something new? Data engineering uses them to split long histories into segments with one objective each.

An LLM labels the steps, and then five people label part of them without seeing the LLM's answers. One label per step comes out, decided by the people's majority.

```
clean streams ──> 1. LLM run ──> 2. sheets ──> 3. people label ──> 4. collect ──> 5. reconcile ──> data engineering
                  labels.csv     one page       one export          all_labels     labels.csv,
                                 per person     file each           .csv           windows.csv
```

**Where this stands:** the LLM's labels are stable, but not yet confirmed by people. The first batch with human labels, `v3_light` round 1, was rejected, because people did not agree with each other well enough. Data engineering therefore has no reviewed labels so far. See [the findings](findings/v3_light_r1.md). Data engineering's first saved run uses the LLM's labels of `run_0007` as they are, and [its run note](../data_engineering/runs/de-v2.0-labels-run_0007/README.md) says what that limits.

**On this page:** [what is labelled](#what-is-labelled) · [setup](#setup) · [the LLM run](#step-1-the-llm-run) · [the reviewed batch](#steps-2-to-5-a-reviewed-batch) · [the config](#the-batch-config) · [how the label is decided](#how-the-final-label-is-decided) · [files](#files-and-what-may-be-committed) · [how the design got here](#how-the-design-got-here) · [limits](#limits)

## What is labelled

A **clean stream** is the cleaned history of one file: a list of states in time order, built by [data engineering's notebook 01](../data_engineering/README.md#clean-streams). A **step** is the change from one state to the next. A **window** is up to 16 consecutive steps to label, with up to 2 earlier steps shown for context.

The LLM and the people see the same window (the first state in full, then one diff per step) and answer by the same written rules, those of the prompt `trajectory_v3`:

| Field | Question | Answers |
|---|---|---|
| `intent_change` | Does the step start a different local objective? | `yes`, `no`, `unclear` |
| `file_identity` | Is it still the same file? | `same_file`, `different_file`, `unclear` |
| `edit_kind` | What kind of edit is it? | `substantive`, `presentation_only`, `anonymization_only`, `no_text_change`, `unclear` |
| `confidence` | How sure is the labeller? | `high`, `medium`, `low`, `unknown` |

The label that matters is **`cut`**, which code derives from the first two fields:

- `yes`: the step starts a new objective, or moves to a different file;
- `no`: it does neither;
- `unclear`: the code does not settle it.

The LLM also writes a short evidence note per step. People do not.

## Setup

From the repository root:

```
uv sync --extra test --extra llm --extra notebooks --extra parsing
```

Only `annotate` (step 1) calls the API. It reads the key from a `.env` file at the repository root, which is gitignored; a variable already set in your environment wins over it:

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Step 1: the LLM run

Skip this step if a run already exists: the first batch uses `run_0007`, so it costs nothing.

1. Build the clean streams with data engineering's notebook 01.
2. Copy `configs/run_0007.yaml` and give it a new `run_id`. List earlier runs under `sampling.exclude_runs`, so that their windows are not drawn again. Keep `sampling.seed`: it also decides which developers are reserved for labelling. `sampling.max_windows_per_developer` limits how many windows one developer can add (`null` for no limit).
3. Run the two stages, and read a few files in `prompts/` between them. They are exactly what is sent.

```
uv run python llm-trajectory-analysis/scripts/label_windows.py --config llm-trajectory-analysis/configs/<run_id>.yaml --stage prepare
uv run python llm-trajectory-analysis/scripts/label_windows.py --config llm-trajectory-analysis/configs/<run_id>.yaml --stage annotate
```

- **Cost:** about $0.11 per window (`run_0007`: 32 windows, 302 labelled steps, $3.63). No new calls start once `llm.max_cost_usd` is reached.
- **Resuming:** run `annotate` again. It calls only the windows without a final answer.
- **Refusals:** `annotate` starts no new calls after the first refused one, because the cause is usually the prompt. Send one test call before any paid run with new wording. Never ask the model for its reasoning, and do not tell it that its answers will train another model.
- **The larger run** is `configs/run_0009.yaml`: 136 new windows with 1,202 steps from 92 developers, at most 3 windows each, for about $15. Together with `run_0007` it is sized to pass data engineering's check of its cut detector. Pay for it only after a reviewed batch has been accepted; none has been so far.
- **Prompts are frozen.** To change one, copy its folder in `src/nep_traj_analysis/prompts/` to a new name and edit the copy.

## Steps 2 to 5: a reviewed batch

One config file controls the batch, and three notebooks run it. For a new batch, copy a file in `configs/batches/`, give it a new `batch` name, and set `CONFIG` in the first cell of each notebook. Commit code changes before step 2, because `key/provenance.json` records the git commit. To run a notebook from the command line:

```
PYTHONUTF8=1 uv run --extra notebooks jupyter-execute --inplace llm-trajectory-analysis/notebooks/label_1_sheets.ipynb
```

| Step | Who | What to do | Result, in `outputs/llm-trajectory-analysis/` |
|---|---|---|---|
| 2 | you | Run `label_1_sheets.ipynb` | `<batch>/sheets/sheet_L1.html`, `sheet_L2.html`, ... and `<batch>/key/` |
| 3 | each person | Open their page in a browser, label, click **Export labels**, send the file back | one JSON file each; you save it in `<batch>/responses/` |
| 4 | you | Run `label_2_collect.ipynb`, again whenever a file arrives | `<batch>_r<round>/all_labels.csv`: every label by everyone |
| 5 | you | Run `label_3_reconcile.ipynb` | `<batch>_r<round>/reconciled.csv`, and `labels.csv` and `windows.csv` for data engineering |

**Rounds.** One collection of answers and its reconciliation is a round, such as `v3_light_r1`. `collect.round` in the config sets the number, and the round's name is used for its folders and its findings file. Once a round is reported, give new answers or new settings the next number. The notebooks refuse other answers or other settings under the same round, so an earlier result is never overwritten.

**Someone did not take part?** List their code under `collect.skipped`. All their steps then count as skipped.

**About the pages**
- Each person gets their own page, with their code and only their windows. The answers stay in their browser until they export.
- Pages show no label of the LLM or of anyone else. Keep `key/` to yourself, since it links the steps to the LLM's labels.
- **Skip this step** means "I make no judgement". `unclear` is a judgement: "I read it, and the code does not settle it". Skips are exported and counted, but they are not votes.
- Pages contain dataset code. Send them only to the people who label, and never publish them.

**About notebook 2.** It also counts answers that the code or the written rules contradict, such as "no text change" on a step whose text changed. The counts change no label. They show early who may have read the form differently.

**About notebook 3.** It shows the settings applied, the labels received, skipped and missing, the agreement, and the number of good labels. Set `LIST = "contested"` to list steps by result, or `INSPECT = "H012"` to see one step with everyone's answers, the LLM's evidence and the diff. Set both back to `None` and run it again before committing, since they show dataset code.

**Using the labels.** In data-engineering notebook 06, set `LABEL_RUNS = ["<batch>_r<round>"]`, then run 06 to 12 again. Notebook 13, which saves a finished run, needs a small change first: it copies the `run_metadata.yaml` of every label run, and a round has none.

## The batch config

There are two configs. People have labelled `v3_light` (round 1). The pages of `v3_b1` are built but not sent, and its 16 windows include the 8 of `v3_light`.

| Setting | `v3_b1` | `v3_light` | Meaning |
|---|---|---|---|
| `sample.min_steps` | 140 | 60 | Size. Whole windows are drawn, the same number from each stratum (language and file size), until there are this many steps. |
| `labellers.llm` | `[run_0007]` | same | The LLM runs that count as labellers. |
| `labellers.human` | `[L1, ..., L5]` | same | One neutral code per person. |
| `assign.llm_share` | 1.0 | 1.0 | **X** for each LLM run: the share of the steps it labels. |
| `assign.human_share` | 0.6 | `null` | **X** for each person, as a share of the steps. |
| `assign.human_steps` | `null` | 30 | **X** for each person, as a number: the most steps each labels. Set this or `human_share`, and the other one to `null`. |
| `assign.min_labels` | 4 | 3 | **N:** the fewest labels per step, LLM and people together. |
| `assign.rule` | `whole_windows` | same | How steps are dealt out. |
| `collect.round` | 1 | 1 | Names the outputs of steps 4 and 5: `<batch>_r<round>`. |
| `collect.skipped` | `[]` | `[L5]` | People who did not take part. All their steps count as skipped. |
| `reconcile.rule` | `human_majority` | same | How one label is decided. |
| `reconcile.min_human_votes` | 2 | same | With fewer people than this, a step gets no label. |
| `reconcile.min_agreement` | 0.66 | same | The share of votes that settles a label: 2 of 3. |
| `reconcile.min_alpha` | 0.5 | same | The agreement between people that the whole batch needs. |
| `reconcile.target_labels` | 100 | 50 | The good labels aimed for. Reported, not enforced. |

| What comes out | `v3_b1` | `v3_light` |
|---|---|---|
| Steps, windows | 141, 16 | 60, 8 |
| Steps per person | 84 or 85 | 28 or 29 |
| Labels per step | the LLM and 3 people | the LLM and 2 people |
| Good labels to expect, if everyone replies | about 120 | about 50 |
| The same, if one person does not | about 115 | about 35 |

The expected numbers come from a simulation in which people are right on 85 to 90 % of steps and skip 5 %. In round 1 of `v3_light`, one person did not take part, and 36 good labels came out. They are not in use, because the batch was rejected.

- **Why whole windows:** to judge one step, a person has to read the window from its start. Dealing single steps would make everyone read almost every window.
- **Fixed once the pages are sent:** everything except `collect` and `reconcile`. A changed sample or assignment needs a new `batch` name. `collect` and `reconcile` can be changed later, under a new round: run notebooks 2 and 3 again, and nobody has to label again. Choose `min_alpha` before anyone labels, though, or the test means little.
- **To add a rule:** write one function and add it to `ASSIGNMENT_RULES` (`human/assign.py`) or `RECONCILE_RULES` (`reconcile/rules.py`), then name it in the config.

### Can the settings all hold?

The size, the steps per person and N limit each other: S steps need N × S labels. With the LLM on every step, P people with `human_steps` each can cover at most

> S = P × `human_steps` / (N − 1)

so 5 people with 30 steps each cover at most 75 steps at N = 3, and 50 at N = 4. With `human_share` instead, the shares must add up to at least N: for `v3_b1`, 1.0 + 5 × 0.6 = 4.

Two checks stop a batch whose settings cannot all hold, before any page is written:
1. **Loading the config** refuses settings that contradict each other whatever is drawn, and names the value that would work.
2. **`label_1_sheets`** checks the windows drawn. Whole windows can make the batch larger than `min_steps`, and they may not divide evenly between people. Its table shows each limit, what the batch has, and what to change.

A target of good labels above the number of steps is shown as `out of reach`, but does not stop the batch. Reaching about 110 good labels takes 141 steps. At N = 3 that is 57 steps for each of 5 people, or 10 people with 30 each.

## How the final label is decided

**Each step** (`human_majority`, voting on `cut`):

| Votes | Result | What data engineering gets |
|---|---|---|
| At least 2 people, and 2/3 of them agree | settled by people | their label |
| People do not reach 2/3, but do once the LLM's vote joins (such as 1 against 1) | settled with the LLM | that label |
| Still not settled | contested | `unclear`: left out of training, but counted in the bounds on the cut rate |
| Fewer than 2 people | too few votes | nothing |

The LLM can break a tie, but it can never outvote people who agree. A **good label** is a settled `yes` or `no`.

**The whole batch** is accepted if people agree with each other well enough on `cut`: Krippendorff's alpha of at least 0.5. Alpha is agreement beyond chance (1 is full agreement, 0 is chance), and it allows for skips and for steps that only some people labelled. A rejected batch writes no files for data engineering.

Notebook 3 also shows alpha with each person left out. That is a side check: leaving someone out after seeing the result would make the test mean nothing.

## Files, and what may be committed

| Location | Contents | Commit? |
|---|---|---|
| `configs/`, `configs/batches/` | One file per LLM run, one per batch | yes |
| `notebooks/label_1_sheets.ipynb`, `label_2_collect.ipynb`, `label_3_reconcile.ipynb` | The batch, step by step | yes, with `LIST` and `INSPECT` set to `None` |
| `results/<run_id>/`, `results/<batch>/` | Aggregate tables | yes |
| `results/<batch>_r<round>/` | Aggregate tables, `metadata.yaml` (settings, git commit), the people's exports in `responses/`, and `step_labels.csv` | yes |
| `findings/<run_id>.md`, `findings/<batch>_r<round>.md` | What a run or a round showed, and what we make of it | yes |
| `../outputs/llm-trajectory-analysis/<run_id, batch or round>/` | Prompts, the LLM's answers, pages, the key, and labels with dataset IDs: row-level files and code | **never** (gitignored) |

The exports and `step_labels.csv` are row-level, but they hold only step and window numbers (`H024`, `W04`), fixed choices and neutral codes. They are committed because people's answers cannot be made again, and because anyone can then recompute the agreement figures. The key that links the numbers to the dataset stays out, like the LLM's evidence notes.

The code is in `../src/nep_traj_analysis/`:
- `windows/`: the LLM run.
- `human/`: gathering, which covers the sample, the assignment, the pages and reading the exports.
- `reconcile/`: deciding the labels. It reads only `all_labels.csv` and imports nothing from `human/`, so either side can change alone.

One more committed table has a row per labelled transition: `results/<run_id>/boundary_points.csv`, from the older whole-group runs. It holds numeric features only, with no code.

The designs are in `docs/superpowers/specs/`: [the LLM run](../docs/superpowers/specs/2026-12-13-stream-window-labelling-design.md) and [the reviewed batch](../docs/superpowers/specs/2026-12-14-human-labelling-design.md).

## How the design got here

**The prompt**

| Version | Runs | What the LLM labelled | What we learned |
|---|---|---|---|
| `trajectory_v1` | `run_0001`, `run_0002` | Whole trajectory groups: phases, contexts, tags, outcomes, recommendations | Groups overlap and are not complete histories of a file. The unit became the window of a clean stream. |
| `trajectory_v2` | `run_0003`, repeated as `run_0004` | Windows: a boundary type (`phase_boundary` or `context_switch`), tags, phases | Where a change happens was stable when repeated (kappa 0.84); which type it is was less so (0.78 over the three classes). |
| `trajectory_v3` | `run_0007`, repeated as `run_0008` | Windows: one main question, `intent_change`, with file identity and edit kind | Stable when repeated (kappa 0.89), with every answer valid. **In use.** |

`run_0005` and `run_0006` hold no labels: the API refused an earlier wording of v3 that asked for a rationale. To run or report v1 runs, see [`group_runs.md`](group_runs.md).

**People.** For v1 and v2, people only read the results. v3 added a blind sheet, so that people could check the LLM by the same rules. Now five people label each batch, and their majority decides. The LLM is one more vote, used only when they do not settle a step.

## Limits

- **Repeat agreement is not accuracy.** The kappas above show that the LLM gives the same answer twice, not that the answer is right. Only an accepted batch can show that, and there is none yet.
- **A reviewed batch is small.** The LLM finds 30 `yes` steps in `v3_b1`, and its windows come from 11 developers. Data engineering's check of its cut detector needs 40 from 20 developers in the held-out part alone, so it cannot pass on such a batch. The batch tells us whether v3's labels can be trusted before we pay for more.
- **`v3_light` leaves no room for skips.** Only two people label most steps, so one skip gives "too few votes". In round 1, one absence cost 16 steps. Its agreement between people is also measured on few steps, and is less certain.
- **A batch cannot leave out the windows of an earlier batch.** The draw knows only the seed and the size, so a batch on new windows needs a small addition to the config first.
- **All windows come from reserved developers,** whom data engineering keeps out of its test split.
- **Labels describe what the code shows,** not what the developer had in mind.
