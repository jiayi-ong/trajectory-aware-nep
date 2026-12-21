# 12 · Adequacy of the cleaned data: findings

Date: 2026-12-19. Notebook: [`notebooks/12_cleaning_funnel.ipynb`](../notebooks/12_cleaning_funnel.ipynb). Tables:
`results/12_cleaning_funnel_*.csv`. Assumptions: `results/12_cleaning_funnel_assumptions.csv`.

## 1. Question

Notebooks 02–11 decide the data-level matters (which observations are invalid, how streams are formed, where y₀ goes,
how each step is labelled) and leave the rest to data engineering (DE) as flags. Applied together:
- how much data is left, and does any language family, file-size band or developer lose much more than the rest?
- how large is each flag, overall and by stratum?
- what is the least that could remain if DE excluded every flagged step?

This notebook cuts no sessions, collapses no states and chooses no targets: those are DE's choices.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 53,614 rows, **all developers**; no split is applied.
- **The EDA's cleaning, in order:**
  1. one text per snapshot (`choose_copy`, notebook 11); the byte-order mark removed from y₀ (notebook 02);
  2. capture defects dropped (notebook 07's rules and settings, on notebook 03's pieces, against distinct
     neighbours): snapshots that start mid-line, and snapshots truncated at the end or start;
  3. pieces stitched where their request links are clean continuations (notebook 10);
  4. y₀ inserted where it is resolved, not stale, and free of capture differences with its kept neighbours
     (notebook 10's checks, run here on the kept snapshots);
  5. every step labelled (`label_steps`, notebook 10). A developer step that bridges a dropped snapshot marked as a
     request inherits "possible AI insertion".
- **Words used.**
  - A **developer step** is a step labelled "developer step"; a **changed** one changes the text.
  - **Retention** of a stratum: its changed developer steps, less the **added** ones, over the changed steps of its
    raw stitched streams (every snapshot, no y₀). An added step comes out of a y₀ that precedes every snapshot of
    its stream, so it has no raw counterpart.
  - **The bound**: retention when every flagged changed developer step is excluded as well.
- **Strata:** language family (the stream's 5-snapshot vote, notebook 03); size band (the stream's median snapshot
  below or at least 10,000 characters); window streams (stitched streams holding one of notebook 07's window
  pieces), which are a stratum and not dropped.
- **Settings and assumptions** A12.1–A12.4, with their limits, are in the parameters cell committed before the run.

## 3. Observations

**What the cleaning leaves** (`12_cleaning_funnel_capture.csv`, `_cleaning.csv`, `_labels.csv`)

| | Count |
|---|---:|
| snapshots | 37,740 |
| dropped as capture defects (291 start mid-line, 974 truncated at the end, 9 at the start; 13 under two) | 1,261 (3.3 %) |
| kept | 36,479 |
| kept but untestable for capture (no distinct neighbour on one side) | 6,346 |
| pieces → streams after stitching | 3,546 → 3,265 |
| y₀ inserted | 5,355 |
| y₀ not inserted: stale, capture difference with a kept neighbour, unresolved | 107, 115, 254 |
| steps | 38,570 |

- One text per snapshot: a neighbouring state settles 57 of the 83 snapshots whose copies differ, the tag count 6,
  the earliest copy 20.
- Checked against the kept snapshots, 115 y₀ differ in capture from a kept neighbour, against 92 from their
  neighbours in notebook 10. That fits a y₀ that is itself a window, compared with a kept full file once its window
  neighbours are dropped; it is not tested.

| Step label | Steps | Changed |
|---|---:|---:|
| AI insertion seen | 2,189 | 2,189 |
| AI insertion unseen | 242 | 240 |
| possible AI insertion | 464 | 439 |
| developer step | 35,675 | 34,409 |

- 12 steps that bridge a dropped snapshot marked as a request carry "possible AI insertion".

**Flags on the 34,409 changed developer steps** (`_flags.csv`, `_similarity_bands.csv`). They come from 1,130 of the
1,141 developers. A further 1,266 developer steps change nothing.

| Flag | Steps | All | Python | JS/TS | < 10k | ≥ 10k | Window streams | Developers with half or more flagged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| untestable for capture | 8,105 | 23.6 % | 23.2 % | 24.3 % | 24.0 % | 21.3 % | 44.3 % | 664 |
| from y₀ | 5,125 | 14.9 % | 14.9 % | 14.7 % | 15.4 % | 12.5 % | 17.1 % | 357 |
| merge-created | 2,521 | 7.3 % | 7.6 % | 6.5 % | 7.5 % | 6.3 % | 0 | 1 |
| pause at or above the gap valley | 2,264 | 6.6 % | 6.5 % | 6.9 % | 5.9 % | 9.9 % | 8.6 % | 43 |
| A-B-A return step or inside an excursion | 2,216 | 6.4 % | 5.0 % | 10.8 % | 5.4 % | 11.8 % | 0 | 5 |
| dissimilar (below 0.5) | 1,327 | 3.9 % | 4.4 % | 2.3 % | 3.5 % | 5.5 % | 0 | 21 |
| whitespace only | 1,323 | 3.8 % | 3.8 % | 4.0 % | 4.0 % | 3.2 % | 1.4 % | 19 |
| redaction flip and real change | 731 | 2.1 % | 2.3 % | 1.6 % | 2.0 % | 2.9 % | 2.9 % | 18 |
| bridges a dropped snapshot | 541 | 1.6 % | 1.7 % | 1.3 % | 0.8 % | 5.6 % | 71.4 % | 4 |
| crosses a stitch | 272 | 0.8 % | 0.8 % | 0.6 % | 0.8 % | 0.8 % | 0 | 0 |
| order unknown (tie) | 251 | 0.7 % | 0.6 % | 1.0 % | 0.8 % | 0.6 % | 0 | 0 |
| A-B-A out step: deletion / insertion / other | 82 / 13 / 190 | 0.8 % | | | | | 0 | 0 |
| redaction flip only | 4 | 0.0 % | | | | | 0 | 0 |
| **any flag** | **16,304** | **47.4 %** | 46.1 % | 50.7 % | 46.3 % | 52.6 % | 90.0 % | 842 |

- **Similarity of changed developer steps:** 30,895 (89.8 %) are at least 0.8; 749 are below 0.4, 1,327 below 0.5
  and 1,870 below 0.6. The counts are nearly flat from 0.4 to 0.65, with no gap at `LOW_SIM`.

**Retention and the bound** (`_retention.csv`)

| Stratum | Streams | Raw changed steps | Developer steps (not added) | Added | Retention | Bound |
|---|---:|---:|---:|---:|---:|---:|
| all | 3,265 | 33,108 | 31,254 | 3,155 | 94.4 % | 54.7 % |
| Python | 2,358 | 24,680 | 23,245 | 2,281 | 94.2 % | 55.7 % |
| JS/TS | 880 | 8,394 | 7,977 | 850 | 95.0 % | 51.8 % |
| unknown family | 27 | 34 | 32 | 24 | 94.1 % | 17.6 % |
| below 10k characters | 2,762 | 26,863 | 25,926 | 2,720 | 96.5 % | 57.2 % |
| 10k characters or more | 503 | 6,245 | 5,328 | 435 | 85.3 % | 43.7 % |
| not window streams | 3,224 | 32,818 | 31,194 | 3,145 | 95.1 % | 55.2 % |
| window streams | 41 | 290 | 60 | 10 | 20.7 % | 2.4 % |

**Developers and streams** (`_developers.csv`, `_concentration.csv`)
- 971 developers have a raw changed step. 8 of them keep no changed developer step apart from added ones; 294 keep
  no unflagged step. 163 developers have no raw changed step but get added steps.
- 12 developers have a retention above 1, which is possible when a y₀ lies between two snapshots with the same text.
- The median developer keeps 100 % (bound 40 %). The top developer holds 4.5 % of raw changed steps and 3.2 % of
  unflagged ones.
- The 1 % of streams with the most flagged steps hold 23.5 % of flagged steps and 18.2 % of changed developer steps;
  the top 10 % hold 53.0 % and 50.3 %.

**Assumptions** (`12_cleaning_funnel_assumptions.csv`)

| ID | Assumption | Status | Measured |
|---|---|---|---|
| A12.1 | The EDA's cleaning drops less than 5 % of snapshots | holds | 3.3 % |
| A12.2 | Python and JS/TS retention differ by at most 5 points | holds | 0.8 points |
| A12.3 | Retention below and above 10,000 characters differs by at most 5 points | fails | 11.2 points |
| A12.4 | No developer with a raw changed step loses all of them | holds with exceptions | 8 / 971 |

## 4. Interpretation

1. **The EDA's cleaning keeps almost all of the data, and keeps the language mix.** Confidence: high; the counts are
   exact under the stated rules. Dropping capture defects costs about 3 % of snapshots.
2. **It keeps less of large files.** Their steps bridge dropped snapshots about seven times as often, so capture
   defects cluster there. Confidence: high for the gap, medium for its cause: the notebook does not split the loss
   by cause.
3. **The bound is a floor, not an estimate.** It excludes every flagged step, including the two largest flags, which
   mark the reach of a method rather than a defect that was seen: "untestable for capture" marks the ends of pieces,
   where the capture tests cannot look, and "from y₀" marks the developer's first edit after an acceptance. What DE
   keeps lies between the bound and the retention, depending on which flags it acts on.
4. **The other flags are small, but uneven across strata.** Each covers under 8 % of changed developer steps. Large
   files and JS/TS streams hold more A-B-A excursions; large files more long pauses and dissimilar steps. The
   notebook does not say why JS/TS differs. The size of the dissimilar flag follows the chosen `LOW_SIM`. Confidence:
   high for the sizes.
5. **No small set of streams holds most of the problems.** Flags are spread over streams roughly in proportion to
   their size, with a mild excess in the most-flagged 1 %. Dropping whole streams would not remove the flags
   cheaply. Confidence: high.
6. **The added steps matter for coverage.** 163 developers have no raw changed step but get added steps: the edit
   right after their acceptance is visible only once y₀ is a state.

## 5. Implications

- **The data is adequate after the EDA's cleaning** (A12.1, A12.2, A12.4). No imputation is needed to reach this.
- **Report results by size band** (A12.3), and with and without window streams, whose text is mostly dropped.
- **For DE:** each flag's size above is what excluding it would cost, overall and by stratum. The two largest flags
  cover at least half of the steps of hundreds of developers, so excluding them would remove most of those
  developers' data. For a developer split, notebook 03's clusters of developers who share content apply.
- **Do not drop whole streams** to remove flags: they are spread over streams.
