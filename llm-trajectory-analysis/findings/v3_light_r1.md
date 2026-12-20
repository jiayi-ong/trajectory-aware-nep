# v3_light, round 1: the first human labels

Date: 2026-12-19. Status: draft for the researcher's review.

**The batch is rejected.** People did not agree with each other well enough on where a new objective starts: alpha is 0.365, and the limit set before labelling is 0.5. So this round neither confirms nor refutes the labels of `trajectory_v3`, and data engineering gets no labels from it.

**How to read this file**

- **Observations** (section 3) state what was measured. **Interpretation** (section 4) states what we think it means and how sure we are. **Implications** (section 5) state what to do next.
- Every number comes from the tables in `results/v3_light_r1/`, written by `notebooks/label_2_collect.ipynb` and `notebooks/label_3_reconcile.ipynb`. The short descriptions of single steps in section 3.5 come from reading their diffs. Steps and windows are named as on the pages (`H015`, `W04`).
- Intervals are 95 % percentile intervals from a window bootstrap: whole windows are resampled, 2,000 times, with seed 20261217.
- Confidence words (high, medium, low) describe how directly the evidence supports a statement. They are not probabilities.

## 1. Question

- **Do people agree with each other** on `cut`, when they label by v3's written rules? This decides whether the batch is accepted.
- **Does `run_0007` give the label that people settle on?**

## 2. Data

- **Batch:** `configs/batches/v3_light.yaml`, sheet ID `v3_light-fd66eae3`. It holds 60 steps in 8 windows of `run_0007`, 2 windows per stratum.
- **Labellers:** `run_0007` labelled all 60 steps. Each step also went to 2 to 4 of five people, who saw no label of the LLM or of each other.
- **Answers:** L1 to L4 sent their files. L5 did not take part, so all 29 of L5's steps count as skipped (`collect.skipped`).
- **Rule:** `human_majority`, with at least 2 people per step and 2/3 agreement.

## 3. Observations

### 3.1 Answers received

| Labeller | Asked | Labelled | Skipped |
|---|---:|---:|---:|
| `run_0007` | 60 | 60 | 0 |
| L1 | 29 | 29 | 0 |
| L2 | 29 | 28 | 1 |
| L3 | 28 | 28 | 0 |
| L4 | 28 | 28 | 0 |
| L5 | 29 | 0 | 29 |

Nobody ticked "The written rules do not settle this step".

### 3.2 Agreement between people

**Alpha on `cut` is 0.365** (0.086 to 0.499), from the 43 steps that at least two people labelled.

| Pair | Shared steps | Same cut | Kappa | One says `yes`, the other `no` |
|---|---:|---:|---:|---:|
| L1, L3 | 13 | 38 % | 0.10 | 3 |
| L1, L4 | 10 | 40 % | 0.00 | 4 |
| L2, L3 | 13 | 69 % | 0.44 | 0 |
| L2, L4 | 15 | 100 % | undefined | 0 |
| L3, L4 | 12 | 58 % | 0.38 | 0 |

- L1 and L2 share no step. L2 and L4 share only steps of window W01, and both say `no` on all 15. With one label only, kappa is undefined.
- **L2, L3 and L4 differ on 9 of the 40 steps that two of them share.** On all 9, L3 says `unclear` and the other person decides. L3 says `unclear` on 9 of 28 steps, L2 and L4 never do, and `run_0007` does on 5 of 60.

**Side check, alpha with one person left out.** It is read after the result and does not decide acceptance.

| Left out | Alpha | Interval | Steps |
|---|---:|---|---:|
| L1 | 0.453 | 0.202 to 0.703 | 40 |
| L2 | 0.156 | −0.162 to 0.333 | 15 |
| L3 | 0.293 | −0.225 to 0.645 | 25 |
| L4 | 0.262 | −0.116 to 0.372 | 26 |

### 3.3 Answers that the code or the written rules contradict

| Labeller | Labelled | "No text change", but the text changed | Text unchanged, but another kind | Excluded edit kind, but intent not `no` | `unclear` with high or medium confidence |
|---|---:|---:|---:|---:|---:|
| `run_0007` | 60 | 0 | 0 | 0 | 0 |
| L1 | 29 | 7 | 1 | 10 | 8 |
| L2 | 28 | 1 | 0 | 0 | 0 |
| L3 | 28 | 0 | 0 | 0 | 0 |
| L4 | 28 | 0 | 0 | 0 | 0 |

One step of the batch has no text change. L1 is the only person who labelled it, as a substantive edit to a different file.

### 3.4 Labels per step

| Result | `no` | `yes` | `unclear` | No label | Steps |
|---|---:|---:|---:|---:|---:|
| Settled by people | 28 | 5 | 1 | 0 | 34 |
| Settled with the LLM | 1 | 2 | 2 | 0 | 5 |
| Contested | 0 | 0 | 4 | 0 | 4 |
| Too few votes | 0 | 0 | 0 | 17 | 17 |

- **Good labels** (settled `yes` or `no`): 36, of which 7 are `yes`. The target was 50.
- **Where they come from:** 26 of the 36 lie in two windows, W01 (15) and W07 (11).
- **Too few votes:** 16 of the 17 steps are window W04, which only L1 and L5 were given. The other one is a step that L2 skipped.

### 3.5 The LLM and people

**On the 34 steps that people settled on their own,** `run_0007` gives their label on 30: 88.2 % (71.4 % to 94.7 %). Always answering `no` would give it on 28 (82.4 %).

| People | LLM `no` | LLM `yes` |
|---|---:|---:|
| `no` | 27 | 1 |
| `yes` | 2 | 3 |
| `unclear` | 1 | 0 |

**The four steps where they differ:**
- `H015`: the LLM says `yes` to the rename of one variable. Both people say `no`.
- `H018`: the LLM reads a changed currency as part of the configuration switch begun one step earlier, so `no`. Both people say `yes`.
- `H057`: the LLM says `no` to a step that adds a parsing helper and rewrites the main function for another field. Both people say `yes`.
- `H042`: the LLM says `no` to a step that completes one handler and restores much of the file. Two of three people say `unclear`.

**Each person against the LLM,** over all the steps they labelled:

| Person | Steps | Same cut | Kappa | One says `yes`, the other `no` |
|---|---:|---:|---:|---:|
| L1 | 29 | 31 % | −0.09 | 12 |
| L2 | 28 | 86 % | 0.43 | 3 |
| L3 | 28 | 64 % | 0.42 | 2 |
| L4 | 28 | 93 % | 0.80 | 1 |

## 4. Interpretation

1. **This round cannot tell us whether v3's labels are right.** Confidence high.
   - A label can only be checked against people who agree with each other, and these people agree too little.
   - The 34 steps that people settled would be thin evidence in any case. Only 5 of them are `yes`, and always answering `no` does almost as well as the LLM.
   - The rejection is also not evidence against v3. In the design's simulation, batches of this size are rejected in a third of cases when people are right on 85 % of steps, even if all five reply.
2. **L1 probably read the form or the rules differently.** Confidence medium.
   - 7 answers say that nothing changed where the text did change, and 10 break a rule that nobody else broke.
   - The files do not show why. It could be the meaning of the edit kinds, the rules on excluded edits, or the page itself.
   - This does not explain the rejection on its own: without L1, alpha is still below 0.5.
3. **L2, L3 and L4 agree on where objectives change, but not on when to abstain.** Confidence low to medium: 40 shared steps, and we saw the pattern only after the result.
   - They never put `yes` against `no`. Every difference is L3's `unclear` against a decision.
   - The LLM's two runs differ in the same way: almost all of their disagreement is about abstaining (`findings/run_0007.md`, section 4).
4. **The LLM may split too much on small edits and miss some real changes.** Confidence low: 3 steps.
   - `H015`, a lone rename, fits the earlier sign of over-splitting (`findings/run_0007.md`, section 4).
   - `H018` and `H057` point the other way.

## 5. Implications

**Now**
- **Data engineering:** use no labels from this round. The notebook wrote no `labels.csv` for it.
- **`run_0009`:** do not pay for it yet. It waits for an accepted batch.
- **The limit of 0.5 and the list of labellers stay as they were.** Changing either to get this round accepted would make the test mean nothing.

**Before anyone labels again**
1. **Go through the form and the rules with L1,** starting with the 8 steps where the edit kind contradicts the text. Do not show the LLM's labels.
2. **Agree on when to answer `unclear`,** with all five people. The 9 steps where L3 abstained and someone else decided are ready-made examples.
3. **Check early.** Ask each person for an export after their first window, and run notebook 2 on it. Section 3.3 would have shown the problem after one window.

**The next batch (recommended)**
- **Use windows that nobody has labelled.** `run_0007` has 24 left. The 8 windows of this batch then serve as practice material.
  - The draw cannot yet leave out an earlier batch's windows. That needs a small addition to the config.
- **Give each step to three people.** With two, one absence cost 16 steps here. At 30 steps per person, five people can then cover at most 50 steps.

**The cheaper alternative** is round 2 on the same pages: L5 labels, and L1 labels again. It could fill window W04. But people would by then have discussed these very steps, so their agreement would look better than it is.

## 6. Limits

- **Small sample:** 8 windows, 43 steps with at least two people, and 5 steps that people settled as `yes`. All intervals are wide.
- **Few shared steps per pair:** 10 to 15, so the pair figures are rough.
- **The side checks were chosen or read after the result.** They suggest what to ask next and prove nothing.
- **The steps that people settle are the easier ones,** so the LLM's 88 % is higher than it would be over all steps.
- **Good labels are not verified labels.** Two people can make the same mistake.
