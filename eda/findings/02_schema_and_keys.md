# 02 · Raw schema, keys and field ownership: findings

Date: 2026-12-11. Notebook: [`notebooks/02_schema_and_keys.ipynb`](../notebooks/02_schema_and_keys.ipynb). Tables:
`results/02_schema_and_keys_*.csv`. Assumptions: `results/02_schema_and_keys_assumptions.csv`.

Numbers without a mark come from the notebook. **[P §n]** marks a published DECODE figure from
[`decode_prior_knowledge.md`](decode_prior_knowledge.md).

## 1. Question

What is in the raw DECODE files? This covers the columns, types and value formats, the key of a row, which fields
belong to the snapshot, the group or the (group, snapshot) pair, and the encoding of the code text. Each answer is
recorded as a checked assumption for cleaning and normalization.

## 2. Data read

- The two raw Parquet files in `data/raw/decode/`: 53,614 rows, dataset version `881621221ba0…`, which is the same
  data as the data-engineering notebooks.
- **All developers**, including those in data-engineering notebook 01's test split. Nothing is fitted or tuned. The
  one threshold (`OWNERSHIP_MAX_SHARE` = 0.01) was fixed before the run.
- Provenance (git commit, packages, settings): `results/02_schema_and_keys_provenance.json`.

## 3. Observations

**Schema**
- 14 columns: two integer timestamps (epoch seconds), one boolean `is_outcome`, and 11 text columns.
- No ID is null, blank or a missing-value string. Values are missing only in `outcome` (1 row), `edit_snippet` (4,710)
  and `edit_full_snippet` (3,092).
- No text value is `""`. Some values are whitespace only: 875 in `edit_snippet` and 640 in `edit_full_snippet`.

**ID formats**
- Group and snapshot IDs are UUIDs.
- Developer IDs have four shapes:

  | Shape | Developers | Rows |
  |---|---:|---:|
  | 64 hex digits | 1,098 | 51,612 |
  | UUID | 39 | 1,989 |
  | 86 hex digits | 3 | 12 |
  | 32 hex digits | 1 | 1 |

- Each developer has one shape. The shapes are not tied to a period or to a set of models.

**Timestamps and keys**
- Snapshots run from 2024-09-07 to 2025-09-28. Every snapshot is later than its group's outcome (lag 1 s to 283.5 days,
  median 3,044.5 s).
- Duration measured from the outcome to the last snapshot reproduces the published 1 s, 49.7 min and 283.5 days
  exactly [P §3]. Measured from the first snapshot it does not (0 s, 26.2 min, 247.5 days).
- (group, snapshot) is unique except for 11 pairs in one group. Their repeated rows differ only in
  `outcome_timestamp`, and this is also the only group with two outcome timestamps.
- Each group has one developer and one model.
- 9,057 of 37,740 snapshots (24.0 %) are held by more than one group. Rows repeat snapshots at a share of 29.6 %.

**Field ownership** (the share of shared snapshots whose copies differ; the share of groups whose rows differ)

| Field | Across copies | Within groups | Owner |
|---|---:|---:|---|
| `edit_timestamp`, `is_outcome` | 0 | 83 %, 45 % | snapshot |
| `edit_full_file` | 0.9 % (83) | 83 % | snapshot |
| `user_id` | 0 | 0 | developer |
| `outcome_timestamp` | 100 % | 0.02 % (1) | group |
| `model` | 90 % | 0 | group |
| `outcome`, `outcome_snippet`, `outcome_full_snippet`, `outcome_full_file` | 99.6–99.9 % | **42.0–42.6 %** | (group, snapshot) pair |
| `edit_snippet`, `edit_full_snippet` | 81–82 % | 79–80 % | (group, snapshot) pair |

**The AI-completion flag**
- 5,619 rows are flagged, holding 2,727 distinct snapshots.
- 3,167 groups (54.3 %) have none. 1,513 have one, 933 have two to four and 218 have five or more.
- A flagged row is usually inside its group: 4,319 inner rows, 1,076 last and 224 first.

**Models and published counts**
- The 20 model values equal the paper's 20 identifiers.
- All seven published counts match exactly [P §1, §3]: rows, groups, developers, models, and distinct snapshots per
  group at the minimum, median and maximum (1, 4 and 424).

**Encoding** (raw rows of the 7 code fields)
- No CRLF, lone CR, other Unicode line break or control character occurs. One byte-order mark appears, in one row's
  four outcome fields.
- `str.splitlines()` and the project's `split_lines` agree on every snapshot's line count.
- Non-ASCII characters appear in 36.7 % of file-text rows.
- Indentation in file text: spaces 95.4 %, tabs 1.1 %, both 0.8 %.
- **51.0 % of file texts end with a newline.** Snippets almost never do (0.9 % of `outcome_snippet`).
- Snapshots have 1 to 1,686 lines (median 126).

## 4. Interpretation

1. **The raw files are the paper's dataset, and the paper's units map onto them.** A published "pair" is a raw row,
   a "trajectory" is a group, and trajectory time starts at `outcome_timestamp`. Confidence: high, from exact matches
   on seven counts and three durations.
2. **A snapshot is one stored observation, and its timestamp, flag, text and developer are snapshot facts.**
   Confidence: high. The 83 text differences are the redaction conflicts that data-engineering notebook 01 examined;
   they are counted here and not read again.
3. **The outcome fields are not group facts.** A group's outcome time and model never change, yet its outcome text
   changes in 42 % of groups. So the outcome text is attached to rows, which is the premise of lead 1. Confidence:
   high for the fact. What the variants are is tested in notebooks 04–05.
4. **`is_outcome` does not mark each group's own completion**, because 54 % of groups have no flag and many have
   several. Confidence: high for the fact; its meaning is tested in notebook 05.
5. **The snippets depend on the group**, not only on the snapshot. This fits lead 6's hypothesis that a snippet is
   defined relative to the group's completion. Confidence: medium; tested in notebook 06.
6. **The developer IDs come from more than one ID scheme.** This is harmless for keys unless one person holds IDs of
   two shapes, which IDs alone cannot show. Confidence: low on the cause.
7. **One group holds two accepted completions under one ID.** Its 11 snapshots appear twice, under two outcome times.
   Confidence: low on the reading; the fact is certain.

## 5. Implications for data engineering

- **Assumptions that hold and can be asserted in the pipeline:**
  - IDs are present;
  - timestamps are epoch seconds;
  - every snapshot is later than its outcome;
  - a group has one developer and one model;
  - a shared snapshot's timestamp, flag and developer agree across copies;
  - text is LF-only with no control characters.
- **No line-ending normalization is needed.** Keep `nep_eval.diffs.split_lines` (LF only); here it agrees with
  `splitlines`.
- **Treat the outcome fields and the snippets as attributes of the (group, snapshot) pair**, not of the group or the
  snapshot. Do not take "the" outcome of a group from its first row until notebooks 04–05 name the rule for its own
  variant.
- **Do not use `is_outcome` as "this group's completion".**
- **Name the empty-snippet cases:** null and whitespace-only are distinct.
- **The final newline is unreliable** (half the files lack one). A normalization rule should decide whether a change
  of only the final newline counts as an edit. Notebook 07 tests whether a missing final newline marks a cut-off file.
- **Lengths:** measure caps and token budgets in both characters and UTF-8 bytes, since a third of files are not
  ASCII.
- **The repeated group:** keep the rule of data-engineering notebook 01, one observation per snapshot. Its two outcome
  times need a decision, because which one is the group's?
- **Open question for the researcher:** whether to ask the dataset owners how `user_id` was produced, and whether any
  person has IDs of two shapes.
