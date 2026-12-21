# 06 · Segment typology: findings

Date: 2026-12-07. Notebook: [`notebooks/06_segment_typology.ipynb`](../notebooks/06_segment_typology.ipynb). Tables: `results/06_segment_typology_*.csv`.

Sources:
- Numbers come from the notebook.
- **run_0002** refers to [`llm-trajectory-analysis/findings/run_0002.md`](../../../../llm-trajectory-analysis/findings/run_0002.md) §5.6.

## 1. Question

Can the segments of notebook 05 be grouped into a few types of work? The benchmark reports results stratified by those types. A good set of types is:
- easy to describe;
- stable when the data is resampled;
- large enough in every type;
- able to place new segments.

If the descriptors have no natural grouping, the strata are defined by rule instead.

## 2. Data read

- **Inputs:**
  - notebook 05's 14,414 segments of 29,817 edits in 3,851 sessions;
  - notebook 04's edit features;
  - notebook 03's change kinds;
  - the LLM's tags, for an external check only.
- **Config:** `data_engineering/configs/notebooks.yaml`:
  - new seed `clara_seed`;
  - new section `typology`. All its thresholds were set before the first run: silhouette ≥ 0.25, smallest mean Jaccard ≥ 0.75, every type ≥ 5 % of segments from ≥ 30 streams, and a guard gain ≥ 0.05.
- **New code** (`nep_data.clustering`, tested in `tests/unit/test_data_clustering.py`):
  - mid-rank percentiles;
  - Gower distance;
  - PAM (BUILD + SWAP), checked against brute force and the swap optimum;
  - the silhouette, checked against its definition.
- **Fitting and placement:**
  - Percentile tables and medoids are fitted on the **11,636 train segments** (2,110 streams).
  - Validation and test segments are placed with the frozen tables.

## 3. Observations

**Descriptors** (run_0002 §5.6: size, length, pace, balance, spread, mid-edit share, formatting share, return present, entry). They are lumpy:
- 66 % of segments are single edits;
- 70 % have spread 0;
- 57 % have mid-edit share 0;
- 97.6 % have formatting share 0;
- 33.9 % contain a return;
- 26 % open a session, and 3.9 % start at a file switch.

Spread and length correlate at Spearman 0.90.

**Choice of K** (CLARA: 5 stream-wise samples of about 2,000; stability: 30 halves of the train streams; guard: 5 column-shuffled copies)

| K | Silhouette | Smallest mean Jaccard | Smallest type | Guard: real − shuffled | Qualifies |
|---:|---:|---:|---|---:|---|
| 2 | 0.307 | 0.81 | 30.3 % | 0.006 | no (guard) |
| 3 | 0.303 | 0.83 | 23.4 % | −0.007 | no (guard) |
| 4 | 0.348 | 0.93 | 18.7 % | 0.004 | no (guard) |
| **5** | **0.360** | **0.87** | **13.3 %, 625 streams** | **0.097** | **yes** |
| 6 | 0.273 | 0.48 | 12.2 % | 0.127 | no (stability) |
| 7–10 | 0.26–0.31 | 0.41–0.56 | 4.2–9.3 % | 0.08–0.135 | no (stability) |

The standard deviation of the shuffled silhouettes is 0.001–0.011.

**The five types** (train shares, with the medians)

| Type | Plain name | Share | Line work | Edits | Pace | Return |
|---|---|---:|---:|---:|---:|---|
| 0 | session openers | 19.7 % | 9 | 1 | 82 s | no |
| 1 | short bursts | 13.3 % | 19 | 3 | 47 s | no |
| 2 | bursts with a return | 15.0 % | 32 | 4 | 42 s | yes |
| 3 | isolated small edits | 33.5 % | 10 | 1 | 219 s | no |
| 4 | isolated large edits with a return | 18.5 % | 71 | 1 | 309 s | yes |

**The types are three yes/no flags.** The flags are: opens a session, several edits, return present. They fix the type for **94.1 %** of train segments. The exceptions are mostly session openers with several edits.

**Sensitivity without `spread`** (the same K, CLARA re-run on the other 8 descriptors)
- Types 0, 2 and 4 are found again (best-matching Jaccard 0.85, 0.79 and 0.83).
- Type 3 is found partly (0.63).
- **Type 1 is not (0.25).** The freed type splits the isolated small edits instead.

**Checks**
- **Splits:** the shares of each split lie within 3 percentage points of train.
- **Language:** Cramér's V of type × language family is 0.057.
- **Developers:** Cramér's V of type × developer is 0.324, against 0.256 with developers shuffled. The 10 largest developers give 22 % of train segments, and 12–27 % per type.
- **LLM tags** (445 labelled train + validation units):
  - 73 % sit in the two burst types, which hold 28 % of segments;
  - the rollback tag is on 35 % of type 4's 20 units, against 7–15 % elsewhere;
  - the context-switch tag is on 35 % in types 3 and 4, against 10–16 % elsewhere;
  - the incomplete-edit tag is on 40–61 % in every type.

**Type × language cells, test split**
- Python: 157–458 segments per type.
- JS/TS: 16–60 per type. Types 1, 2 and 4 hold fewer than 30; type 4 has 16 segments from 9 streams.

**Runtime:** 4–5 minutes, almost all of it the choice of K. Peak memory is about 1 GB.

## 4. Interpretation

1. **The segments have weak but real structure at K = 5, and only there.** Confidence: medium.
   - At K ≤ 4 the real data groups no better than shuffled data, so those groups come from single descriptors with point masses.
   - At K ≥ 6 the types are not found again in resampled halves.
   - A silhouette of 0.36 is "weak structure" on Kaufman & Rousseeuw's scale.
2. **The types are essentially a rule on three flags.** Confidence: high, as a description of these types. The flags were picked after seeing the medians, so this is not an independent test. Size and pace follow from the flags rather than defining the types.
3. **One of the five types depends on the descriptor weights.** Confidence: medium. Because spread copies length, "one edit or several" weighs double. Without that double weight, "short bursts" is not a type.
4. **The types are not language or a few developers in disguise.** Confidence: high for language, medium for developers. The association with developers is above chance, but no type is concentrated in a few developers.
5. **The labelled sample is biased towards bursts.** Confidence: high. This matches notebook 05's finding that labelled sessions have shorter gaps than the population. Any agreement with the LLM measured on these labels mostly describes bursts.

## 5. Implications for data engineering

- **Use** `segment_types.parquet` in `outputs/data_engineering/06_segment_typology/`. It has one row per segment: descriptors, `type`, `stratum` (the types) and `rule_stratum` (run_0002's fallback). The same folder holds the frozen `percentile_tables.parquet`, `medoids.parquet` and `provenance.json`.
- **My calls:**
  - The thresholds were fixed in the config before running.
  - The guard is part of the qualifying criteria. "Can be described in plain words" is judged, not computed.
  - Stability uses halves of the streams without replacement.
  - Spread is the mean distance of the largest block from the segment's median line.
  - Formatting share counts whitespace-and-layout transitions only.
  - A file switch is a first edit with similarity below 0.5.
  - A labelled unit belongs to the segment that holds its last edit.
- **Open decisions for the researcher:**
  1. **Strata.** Use the five k-medoids types, or the **five-way flag rule**: opener / one edit / one edit with a return / several edits / several edits with a return. The rule agrees with the types for 94 % of segments, is exact and transparent, needs no frozen tables, and does not depend on descriptor weights. **My recommendation is the flag rule**, reported as a rule and not as discovered structure.
  2. **Size.** Should size also enter the strata? Within the types, a return already goes with large single edits (71 against 10 lines).
  3. **JS/TS:** per type, or pooled across types (thin test cells)?
- **Not done:**
  - the normalized mutual information with a stream-bootstrap interval against the LLM tags (the tag shares per type are shown instead);
  - FasterPAM;
  - hierarchical clustering as a diagnostic.
