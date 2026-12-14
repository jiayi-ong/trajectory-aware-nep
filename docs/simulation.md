# Simulated development trajectories

This file explains the simulator behind the metric assessments in `metric-assessment/`: how it works, how to configure it, and what it cannot represent. The metrics themselves are defined in [`metric-definitions.md`](metric-definitions.md). The code is in `src/nep_assess/simulation/`.

## 1. Why simulate

The assessments ask whether each metric measures what it claims. That needs data where the right answer is known. Real traces (DECODE) do not say which edits a developer meant to keep, which a model "really" anticipated, or whether a later line is the same edit or a coincidence.

The simulator builds development traces from **latent edit units**. A unit is one change at one place in a file. Its full history is recorded: added, kept, modified, rolled back, restored. The metrics see only the rendered file text. The latent history is the ground truth they are checked against.

Every result from simulated data is therefore **conditional on the simulator's generative model** (section 6). The simulator is a test bench for the metrics, not a model of real developers.

## 2. How a dataset is generated

### 2.1 Overview

```
developer (random effects)
  └── trajectory: base file + edit units + latent states y_0 .. y_{T-1}
        └── rendered text of each state
              └── examples: every anchor a = 0 .. T-2, with futures y_{a+1} .. y_{T-1}
                    └── prediction of a policy (text, plus its latent changes)
```

### 2.2 Code (`codegen.py`)

Each trajectory has a **base file**: a few Python-like functions built from a small vocabulary. The code only needs to look like code to a line diff; it is never run.

- **File size grows with trajectory length.** A file has `min_functions` functions, plus `functions_per_step` more per snapshot. A long trajectory then has room for all its edits.
- **Function bodies.** Each has 6 to 10 statements and ends with a `return` line.
- **Generic lines.** A share of lines (`generic_line_rate`) is drawn from five generic lines such as `    return result` and `    pass`. Repeated text is the main stress for line alignment.

### 2.3 Edit units (`units.py`)

A unit is an **insert** (new lines at a gap), a **delete** (removes base lines) or a **replace** (removes base lines and adds new ones).

- The operation is drawn from `op_mix`.
- The size, in lines, is Geometric with mean `edit_size_mean`.
- The site is a free place inside a function body, never the `return` line.
- Units never overlap: at least one untouched base line separates any two units of a trajectory.
- A unit's new lines are distinct from each other and from the lines it replaces. This keeps the latent truth unambiguous.

Each insert or replace unit has three **variants** of its new lines:

| Variant | Meaning |
|---|---|
| 0 | as first written |
| 1 | the developer's later partial edit: one line changed |
| 2 | a model's corrupted copy: one line changed differently |

A **latent state** is the set of active units, each with its variant. Rendering a state gives the file text. Inactive units leave their base lines in place.

### 2.4 The developer process (`developer.py`)

The process has three levels, because examples from one developer are not independent (`nep-evaluation.md`, section 3).

**Developers.** Each developer has 1 + Poisson(`trajectories_per_developer` − 1) trajectories. Each developer also has random effects: every event probability is multiplied by a Gamma factor with mean 1 and coefficient of variation `developer_heterogeneity`, then renormalized. So some developers roll back more and some explore more.

**Trajectories.** The number of snapshots T is a rounded log-normal draw with median `length_median` and spread `length_sigma`. It is truncated to the range [2, `length_cap`].

**Steps.** At each step from $y_{t-1}$ to $y_t$, two things happen in order:

1. Transient units whose lifetime has ended are removed.
2. One event is drawn.

| Event | What happens |
|---|---|
| `add_planned` | a new unit that is meant to last |
| `add_transient` | a new unit that is removed again after a Geometric lifetime (mean `transient_mean_life` snapshots) |
| `rollback` | an active planned unit is removed |
| `restore` | a rolled-back unit comes back as first written |
| `modify` | one line of an active unit is changed (variant 1) |
| `idle` | nothing changes: a duplicate capture |

An event that is impossible in the current state is dropped, and the others are renormalized. For example, `rollback` is impossible with no active planned unit.

"Planned" is only the developer's intent. A planned unit can still be rolled back, and all truth is read from what actually happens to the unit.

### 2.5 Examples (`generate.py`)

Every anchor $a = 0, \dots, T-2$ is one example. The model sees the anchor state $x = y_a$. The metrics also get the futures $y_{a+1}, \dots, y_{T-1}$, so the follow-up is $F = T - 1 - a$.

### 2.6 Prediction policies (`policies.py`)

A policy is a simulated model. It reads the trajectory's latent future, because that is how *skill* is simulated: a skilled policy "knows" more of what the developer does next. The metrics never see the latent future.

A policy builds its prediction from the anchor state in this order:

1. **Next-step changes.** Each unit change from $y_a$ to $y_{a+1}$ is included with probability `p_next`. If `p_next_transient` is set, changes that the developer undoes before `stable_k` snapshots use that probability instead. This separates a model's recall of lasting edits from its recall of edits that are soon undone.
2. **Future changes.** A unit that first changes at offset $j$ in `future_offsets`, and then stays for `future_k` snapshots, is included with probability `p_future`. This is anticipation.
3. **Errors on included changes.**
   - With probability `p_corrupt`, the corrupted variant is used.
   - With probability `p_wrong_site`, an included insert is moved to a free gap. Deletes and replaces are never moved.
4. **Repeated copy.** If `repeat_last` is set, every unit added in the step into the anchor is copied again right after itself.
5. **Invented edits.** A Poisson(`hallucinations`) number of new insert units is added at free gaps.
6. **Output.**
   - With probability `p_abstain`, the anchor is returned unchanged.
   - With probability `invalid_rate`, the output is invalid (missing).
   - With `invalid_mode = "on_miss"`, only wrong predictions can go missing. This is informative missingness.

**Named presets** (`PRESETS`, and `realistic(θ)`):

| Preset | Behaviour |
|---|---|
| `no_change` | returns the anchor |
| `next_oracle` | every next-step change |
| `stable_oracle` | only next-step changes still in place through $k = 2$ |
| `transient_chaser` | only next-step changes undone before $k = 2$ |
| `anticipator_2` | only changes that first appear at offset 2 and then last |
| `hallucinator` | only invented edits (mean 1) |
| `over_editor` | `next_oracle` plus 2 invented edits on average |
| `wrong_site` | `next_oracle`, with every insert moved |
| `partial_content` | `next_oracle`, with every added text corrupted in one line |
| `repeat_last` | repeats the previous step's added lines |
| `abstainer` | `next_oracle`, but returns the anchor half the time |
| `realistic(θ)` | `p_next` = θ, `p_future` = θ/2 at offsets 2 and 3; invented edits (1 − θ), wrong site 0.3(1 − θ), corruption 0.3(1 − θ) |

### 2.7 Ground truth (`truth.py`)

For each latent change of a prediction, the simulator records its **latent retention** at every later offset $h$:

$$
\rho^{\text{latent}}(c, h) = \frac{\#\text{removed lines still absent at the unit's place} + \#\text{added lines present at the unit's place}}{\#\text{removed} + \#\text{added}}
$$

This mirrors the text rule `retention_v1` (`metric-definitions.md`, section 3). The difference is that it looks only at the unit's own place, so it cannot be fooled by the same text elsewhere. Notebook 08 compares the two.

### 2.8 Nuisance and capture transforms (`transforms.py`)

Each transform changes an example's text without re-drawing the prediction, so original and transformed examples are paired:

- **Nuisance transforms (notebook 04).**
  - `shift`: prepend unrelated code to every state.
  - `add_scaffold`: append unrelated unchanged code.
  - `unrelated_edit`: append unrelated code to the futures from offset 2 on.
- **Capture transforms (notebook 07).**
  - `duplicate_snapshots`: insert identical copies of later snapshots.
  - `drop_snapshots`: remove later snapshots, merging transitions.

  Neither touches $y_1$.

### 2.9 Randomness and common random numbers (`seeding.py`)

Every random draw comes from `numpy.random.SeedSequence(seed, spawn_key=(stream, ...))`. The key names the stream and the position, for example (scenario, replicate, developer, trajectory, anchor). The streams are DATA, CODE, MODEL, TRANSFORM and BOOT. This has three consequences:

- **Regeneration.** Any developer or trajectory can be regenerated alone, and the result does not depend on generation order.
- **Paired policies.** Changing a policy never changes the data, so two policies are always compared on identical trajectories.
- **Monotone doses.** Within the MODEL stream, each purpose has its own generator, and a unit is included when its uniform draw is below the policy's probability. Policies and dose levels therefore share their draws. Raising a probability only ever adds units, so dose-response curves are monotone by construction and paired differences have little noise.

## 3. Configuration guide

### 3.1 Scenarios (`metric-assessment/configs/scenarios.yaml`)

A scenario is a named set of `Scenario` settings. A setting left out keeps its default.

| Setting | Default | Meaning |
|---|---|---|
| `event_probs` | add_planned 0.5, add_transient 0.2, rollback 0.07, restore 0.03, modify 0.05, idle 0.15 | base probability of each event; must sum to 1 |
| `transient_mean_life` | 1.5 | mean snapshots a transient unit stays (at least 1) |
| `op_mix` | insert 0.55, replace 0.25, delete 0.2 | operation of a new unit |
| `edit_size_mean` | 2.0 | mean lines per unit |
| `length_median`, `length_sigma`, `length_cap` | 4, 1.37, 25 | trajectory length: log-normal median and spread, upper cap |
| `trajectories_per_developer` | 5.0 | mean trajectories per developer |
| `developer_heterogeneity` | 0.5 | spread of the developer random effects (0 = identical developers) |
| `code.min_functions` | 3 | functions in every base file |
| `code.functions_per_step` | 0.5 | extra functions per snapshot |
| `code.body_lines` | (6, 10) | statements per function body |
| `code.generic_line_rate` | 0.1 | share of generic lines |

The eight presets:

| Preset | What it changes | Used to test |
|---|---|---|
| `exploratory_churn` | 30% transient additions, 8% rollbacks | the reference scenario: lasting and transient edits side by side |
| `stable_build` | 70% lasting additions, little churn | a setting where persistence should matter little |
| `rollback_heavy` | 25% rollbacks | removal of lasting work |
| `refactor_partial` | 33% one-line modifications | partial retention |
| `idle_captures` | half the captures change nothing | the snapshot clock |
| `repeated_text` | half of all lines generic | line alignment |
| `large_edits` | units of 5 lines on average | block size |
| `short_traces` | median 2 snapshots | censoring |

How much churn a scenario has can be read off one number: the share of next-step changes that the developer undoes within two snapshots. It is 20% in `exploratory_churn` and 6% in `stable_build`.

To add a scenario, add a block to `scenarios.yaml` and name it in a notebook's `OVERRIDES["scenarios"]`. For example:

```yaml
heavy_churn:
  event_probs: {add_planned: 0.3, add_transient: 0.5, rollback: 0.1, restore: 0.02,
                modify: 0.03, idle: 0.05}
  transient_mean_life: 2.0
```

### 3.2 Policies

Use a preset by name, `realistic(0.7)`, or any `PolicySpec`:

```python
from nep_assess.simulation.policies import PolicySpec, policy

policy("next_oracle")
policy("realistic(0.6)", invalid_rate=0.2)                      # a preset with an override
PolicySpec("lasting_only", p_next=1.0, p_next_transient=0.0)    # skips edits that get undone
```

| Setting | Default | Meaning |
|---|---|---|
| `p_next` | 0 | probability of including each next-step change |
| `next_filter` | "all" | "stable" or "transient" restricts the next-step changes to those that last, or are undone, through `stable_k` |
| `stable_k` | 2 | the $k$ of the filters and of `p_next_transient` |
| `p_next_transient` | None | probability for next-step changes undone before `stable_k`; None = `p_next` |
| `p_future`, `future_offsets`, `future_k` | 0, (), 2 | anticipation of lasting changes first made at the given offsets |
| `hallucinations` | 0 | mean number of invented insert edits |
| `p_wrong_site`, `p_corrupt` | 0, 0 | misplaced inserts; one corrupted line |
| `repeat_last` | False | repeat the previous step's additions |
| `p_abstain` | 0 | return the anchor unchanged |
| `invalid_rate`, `invalid_mode` | 0, "random" | missing outputs; "on_miss" makes only wrong outputs go missing |

### 3.3 Notebook settings

Every notebook starts from `metric-assessment/configs/base.yaml`, and its `OVERRIDES` cell changes:

- the scenarios;
- the policies;
- the metrics;
- the number of developers;
- the bootstrap replicates;
- `extra`, the notebook's own doses and margins.

The merged settings are saved as `resolved_config.yaml` with `provenance.json`, which records the git commit, so every result can be regenerated. See `metric-assessment/README.md`.

### 3.4 Using the simulator directly

```python
from nep_assess.config import AREA, load_config, load_scenarios
from nep_assess.evaluate import run_metrics
from nep_assess.simulation.generate import predict_dataset, simulate_dataset
from nep_assess.simulation.policies import policy

config = load_config(AREA / "configs" / "base.yaml", {}, notebook="scratch")
scenario = load_scenarios(config)["exploratory_churn"]
trajectories = simulate_dataset(scenario, n_developers=40, root_seed=config.seed)
inputs, truth, predictions = predict_dataset(trajectories, policy("realistic(0.6)"),
                                             scenario, config.seed)
runs = run_metrics(["edit_f1", "durability"], inputs)
print({key: run.primary for key, run in runs.items()})
```

`inputs` hold text only and are what the metrics see. `truth` has one row per latent change of each prediction, with its latent retention path.

## 4. Calibration against DECODE

Notebook 00 compares the reference scenario with what the DECODE paper reports (`eda/findings/decode_prior_knowledge.md` on the `analysis/eda` branch). The simulated data is a single run with 114 developers.

| Quantity | Simulated | DECODE |
|---|---|---|
| median snapshots per trajectory | 4 | 4 |
| mean pairs per trajectory | 6.4 | 9.19 |
| mean trajectories per developer | 5.6 | 5.1 |
| removal share of first edits | 0.21 | 0.214 |

**Not calibrated, because DECODE does not report them:**

- the size of adjacent edits;
- the share of no-edit transitions;
- how often an edit is undone at the next steps.

These are scenario settings. The last one decides how much persistence can matter at all, so results should be read across scenarios, not from one.

**Cost.** Per 1,000 examples, simulation takes about 0.4 s and prediction 0.6 s. Scoring all 20 metrics takes 4.3 s on a cold alignment cache.

## 5. Checks of the simulator

| Check | Where |
|---|---|
| Same seed gives identical text; another seed differs; a developer regenerated alone matches the full run | `tests/unit/test_simulation.py`, notebook 00 |
| Each latent change is exactly one diff block (no generic lines) | `test_simulation.py` |
| `next_oracle` predicts $y_1$ exactly; `no_change` predicts the anchor | `test_simulation.py` |
| Raising a probability only adds true changes (common random numbers) | `test_simulation.py` |
| Stable and transient filters, and `p_next_transient`, split next-step changes as stated | `test_simulation.py` |
| Text retention equals latent retention when there are no repeated lines | `test_simulation.py` |
| Recovered lengths and operation shares match their settings | `test_simulation.py` |
| A step changes the text exactly when it changes the latent state, with and without repeated generic lines | `test_simulation.py` |

## 6. Limitations

Each limitation below says what the simulator leaves out and which assessments it could affect.

**What the code and edits look like**

- **One file, Python-like, never run.** DECODE is 25% JavaScript and TypeScript, and real edits can span files. Nothing here measures functional correctness.
- **Units never overlap, and most steps change one unit.** Real transitions often bundle several nearby edits, which `diff_v1` may merge into one block. Matching and retention are therefore easier here than on real data (notebooks 02, 08).
- **No moves, renames or reformatting.** Partial edits change exactly one line. `retention_v1` treats a move as a delete plus an insert. Its weakness there is documented but not measured (notebook 08).

**What the models do**

- **Invented edits are inserts only, and never land where the developer later edits.** A hallucination is never correct by accident, and invented deletions are not simulated (notebooks 02, 05).
- **Wrong-site errors move inserts only.**
- **Errors are independent across units.** A policy's draws are independent per unit and per purpose. Real models have systematic, correlated errors (for example, always missing deletions), which can change how metrics rank them (notebook 10).

**What the developers do**

- **Developer effects are weak.** Developers differ only through their event probabilities, so examples are only mildly clustered: design effects between about 0.7 and 2.7 (notebook 09). Real developers likely differ more. Their intervals would then be wider and power lower than notebook 09 reports.
- **Trace lengths are capped at 25 snapshots.** DECODE has up to 424, and its mean pairs per trajectory is higher (9.2 against 6.4). Long horizons and large survival budgets are under-represented.
- **Traces end independently of the edits.** A trace ends when its drawn length is reached. Real sessions may end *because* an edit was abandoned. Notebook 06 adds that case on purpose and shows that it biases every retention metric.
- **No-edit targets come only from idle captures.** In DECODE, unchanged snippet states may come from edits elsewhere in the file. Their real share is unknown, and it sets the size of the population that FIR and unnecessary lines use.
- **Churn is a setting, not a measurement.** The share of edits that are undone soon after is chosen per scenario. DECODE reports that retention of the original completion is bimodal (near 0% or 100%) and that 31% of completions are abandoned within 15 minutes. It does not report step-by-step reversion. How often persistence changes model rankings (notebook 10) scales with this unknown rate.

**Circularity.** The simulator was written with the same ideas of "lasting" and "transient" edits that motivate the metrics. Three things limit the risk:

- truth is read from latent units, while the metrics read only text;
- stress scenarios target known weak points: repeated text, partial edits, short traces and idle captures;
- verdicts are declared before each run.

Even so, a metric that passes here has shown that it can recover the construct *as the simulator defines it*. Whether real development behaves this way has to be checked on DECODE.

## 7. Code map

| Module | Contents |
|---|---|
| `seeding.py` | streams and `rng_for` |
| `codegen.py` | `CodeStyle`, base files, unit lines and free sites |
| `units.py` | `EditUnit`, latent states and `render` |
| `developer.py` | `Scenario`, the developer process and `simulate_developer` |
| `policies.py` | `PolicySpec`, presets, `realistic(θ)` and `predict` |
| `truth.py` | latent retention, and the mapping of text blocks to latent changes |
| `transforms.py` | nuisance and capture transforms |
| `generate.py` | `simulate_dataset`, `predict_dataset`, `reference_table` |
| `export.py` | `balanced_lengths`, `truncate`, `contract_record`, `write_dataset`: a synthetic dataset in the evaluation pipeline's data contract (`evaluation/notebooks/synthetic_dataset.ipynb`) |
