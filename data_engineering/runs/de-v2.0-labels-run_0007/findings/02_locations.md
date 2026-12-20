# 02 · Locations: findings

Date: 2026-12-13. Notebook: [`notebooks/02_locations.ipynb`](../notebooks/02_locations.ipynb). Tables:
`results/02_locations_*.csv`. Code: `src/nep_data/locations.py`, tested in
`tests/unit/data_engineering/test_data_locations.py`.

## 1. Question

Can a structural rule say where each step of a clean stream edits the file, and how often does the work move to
another part of it?
- How many substantive steps can the rule map to named units?
- How often does the rule find a location switch?
- How do both differ by language family, file size and granularity?

**Why it matters.** Under the research owner's decision of 2026-12-13, a segment is one objective, cut at intent
changes and at changes of file. Location is not a cut, so the labelling prompt `trajectory_v3` neither asks for it
nor shows it. Location becomes a feature that this pipeline computes itself.

## 2. Data read

- **Input:** the clean streams of notebook 01, all developers, with no split applied:
  - 3,265 streams, 41,834 states and 38,570 steps;
  - 35,929 of the steps are substantive.
- **Units**, found with tree-sitter in each stream's language family:
  - At the **top** level: top-level definitions, plus module-level blocks between them.
  - At the **member** level: the same, with each method of a top-level class as a unit of its own.
  - For `js_ts`, the grammar is chosen per state, as in EDA notebook 08.
- **Rule:** a step touches the units of its changed non-blank lines, aligned as in the labelling prompt's diff. It
  is a location switch when its units and those of the previous substantive step are both reliable, nonempty and
  disjoint (notebook header).

## 3. Observations

**The unit extraction holds.**
- No changed line of any step falls outside every unit (`outside` = 0 at both levels).
- 28,440 changed lines fall inside top-level ERROR nodes, at both levels.

**About one state in ten has code that tree-sitter cannot parse at the top level:**

| Family | States | States with a top-level ERROR node |
|---|---:|---:|
| python | 31,008 | 3,375 (10.9 %) |
| js_ts | 10,743 | 989 (9.2 %) |
| unknown | 83 | no grammar |

**89.3 % of substantive steps map to units:**
- 10.6 % are unreliable, because a changed line is inside a top-level ERROR node.
- 0.1 % (51 steps) belong to the `unknown` family, which has no grammar.
- **By family and size band:**
  - js_ts: 94.7 % mapped under 10k characters, 81.7 % from 10k;
  - python: 88.6 % and 87.0 %.

**The rule decides 78.0 % of substantive steps and rarely finds a switch.**
- **Why the rest are undecided:** a stream's first substantive step, an unreliable step, and the step after an
  unreliable one are `unclear`.
- **Switch rate among decided steps:**

  | | Top level | Member level |
  |---|---:|---:|
  | All | 2.4 % (667 steps) | 3.3 % (914 steps) |
  | python | 2.8 % | 3.8 % |
  | js_ts | 1.3 % | 1.9 % |
  | js_ts, from 10k characters | 0.1 % | 0.7 % |

**Many steps touch several units, or only module-level blocks.**
- **Several units:** 25.9 % (top) and 29.6 % (member) of mapped steps touch more than one unit. At the member level,
  9.9 % touch four or more.
- **Python files of 10k characters or more:** 46.5 % of their mapped steps touch more than one unit at the member
  level.
- **Blocks only:** 34.4 % of mapped steps in Python and 45.4 % in JS/TS touch only module-level blocks.

## 4. Interpretation

1. **The rule measures where edits land reliably, but it is a weak detector of moves.** Two things make switches
   rare. Confidence medium: the mechanism follows from the rule's definition, and the numbers show its size.
   - **Bundled steps:** a step often bundles edits in several units, so the step that moves to a new function often
     still shares a unit with the step before, and an overlap means no switch.
   - **Large blocks:** many files, scripts and notebook exports especially, are mostly module-level statements. All
     their edits land in one large block, which can never switch.
2. **Location at this granularity is not what the trajectory_v2 model called a context.** A first check on
   `run_0003`'s labelled steps found that the rule calls most of the model's context switches "no". This check is
   ad hoc; it will be reproduced in the trajectory_v3 review notebook. Confidence low until then.
3. **Unreliable steps are not random.** They are steps whose code is half-typed at the top level, such as a function
   header still being written.
   - In the trajectory_v3 pilot (`llm-trajectory-analysis/findings/run_0007.md` §3.5), the model labels them less
     often as intent changes than mapped steps (6–8 % against 16 %), and more often `unclear` (16–18 % against 8 %).
     Half-typed code mostly continues the work before it.
   - A detector that drops unreliable steps would drop a tenth of the steps, not random ones. Keep them, with the
     unreliable flag as a feature.
   - Confidence low: the pilot has 49 such steps.

## 5. Implications

1. **Use location as a feature, not as a cut.** This agrees with the research owner's decision. Useful features are:
   - the number of touched units;
   - whether a step touches only blocks;
   - the location switch;
   - whether a step is unreliable.
   The trajectory_v3 review compares them with the intent labels.
2. **Do not use the location switch as a stand-in for the model's context switch,** or for an intent change, until
   that review has measured how they relate.
3. **If a more sensitive location signal is needed,** two options:
   - a rule that fires when a step enters a unit that the previous step did not touch;
   - smaller module-level blocks, for example split at top-level calls or comments that act as section headers.
   Both are untested.
4. **Keep the member level as the default.** It decides the same steps as the top level, separates methods, and finds
   37 % more switches. The choice can be revisited after the review.
