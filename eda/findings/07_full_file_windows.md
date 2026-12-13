# 07 · Windows and truncated snapshots in the "full" files: findings

Date: 2026-12-13. Notebook: [`notebooks/07_full_file_windows.ipynb`](../notebooks/07_full_file_windows.ipynb).
Tables: `results/07_full_file_windows_*.csv`. Assumptions: `results/07_full_file_windows_assumptions.csv`.

Lead 4 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). Snapshots that lose their end and get it back
are a lead from the exploratory data engineering; the rule used here is this notebook's own.

## 1. Question

Is `edit_full_file` (and `outcome_full_file`) always the whole file? Are some snapshots windows, or cut short at their
end or at their start?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots in 3,546 streams (notebook 03's
  shared-snapshot streams), **all developers**; no split is applied.
- Tests compare a snapshot with its **distinct neighbours**, the nearest earlier and later snapshots with another
  text, so a state and its exact repeats are tested once. 31,339 snapshots have both.
- Settings, in the parameters cell committed before the run:
  - **truncation** (`nep_eda.capture.truncation_runs`): a state loses at least `TRUNC_MIN_LINES` = 5 non-blank lines
    at one end; a state at most `TRUNC_MAX_K` = 7 states later holds at least `TRUNC_RESTORE_SHARE` = 90 % of them
    again, in order; every state from the cut up to the restore is truncated; a run of more than one state must start
    with a mid-line cut. `TRUNC_MAX_K` is set with the table of run lengths in view; the counts at 1, 2, 5, 10 and 20
    are reported, and `TRUNC_MIN_LINES` at 3 and 10;
  - `WINDOW_STREAM_SHARE` = 0.5 (also 0.3 and 0.7);
  - large ordinary streams: median file of at least `LARGE_FILE_CHARS` = 10,000 characters;
  - the aligned-start search: `ALIGN_LINES` = 5, `ALIGN_MIN_MATCH` = 3.
- **Definitions.** A text **starts mid-line** relative to a neighbour when its first line is a proper suffix of a line
  the neighbour holds in full. **Ends mid-line** is the mirror test.

## 3. Observations

**No global size cap.** The 10 largest character and byte lengths each belong to one text. The maxima are 75,239
characters and 1,687 lines.

**Windows**
- **291 snapshots (0.77 %) in 88 streams start mid-line** relative to a distinct neighbour, 120 relative to both.
- Their median length is 18.5k characters (10th–90th percentile 10.7k–33.6k), against 4.3k for all snapshots.
- **42 window streams** (332 snapshots) have at least half of their snapshots starting mid-line; 50 at a share of
  0.3 and 12 at 0.7. Their median sizes range from 0.4k to 46.9k characters (median 20.2k).
- **Window snapshots keep an almost constant length within a stream:**

| Relative length range within a stream | Window streams (39) | Large ordinary streams (379) |
|---|---:|---:|
| 25th percentile | 0.5 % | 7.2 % |
| median | **1.9 %** | 37.5 % |
| 75th percentile | 4.3 % | 74.2 % |

36 of the 39 are steadier than the median ordinary stream.

**Truncated at the end**

| `TRUNC_MAX_K` | 1 | 2 | 5 | **7** | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|
| Snapshots | 524 | 727 | 1,033 | **1,183** | 1,256 | 1,422 |
| Streams | 213 | 230 | 241 | **244** | 244 | 244 |

- Runs by length (limit 20): 447 of 1 state, 83 of 2, then 28, 27, 14, 13, 12 for 3 to 7, and 24 runs spread over
  8 to 19.
- With `TRUNC_MIN_LINES` 3 and 10: 1,259 and 1,044 snapshots.
- 2,154 snapshots (1,710 cuts) lose at least 5 lines at their end; 661 of these cuts are restored within 7 states.
- The 1,183 truncated snapshots: 90 % have no final newline; median 10.3k characters; **only 5 also start mid-line**;
  581 also end mid-line against both neighbours.

**Ending mid-line against both neighbours, outside truncation runs: 578 snapshots**

| Lines missing after the shortened last line | Snapshots | Streams |
|---|---:|---:|
| 0 (only the last line is shorter) | 127 | 67 |
| 1–4 | 158 | 92 |
| 5 or more | 293 | 153 |

**Truncated at the start:** 29 snapshots in 14 streams; 17 also start mid-line, 8 are in window streams.

**Steps that show changes that never happened** (34,194 stream steps)
- 359 cross a moved window start; 1,880 go into or out of a truncated snapshot; **2,194 (6.4 %) do either**.
- 956 more touch a snapshot of the 578 above.
- y₀ and S0 differ in window start for 74 of 4,661 groups (median y₀ 18.3k characters).

**Windows the neighbour test could miss**
- The first-line signature finds 29 of the 39 known window streams (recall 74 %), and 2 large ordinary streams
  (4 snapshots).
- The aligned-start search, over 2,732 streams, finds 2 missed window streams (29 snapshots).

## 4. Interpretation

1. **Some "full files" are windows into larger files**: under 1 % of snapshots, in about 40 streams of large files.
   Each window keeps a nearly constant size while it moves. Confidence: high for existence; the count is a lower
   bound, but two searches find only 2 missed streams each.
2. **The window budget is not one fixed number of characters, bytes or lines.** It varies from stream to stream. A
   per-stream or token-based budget is a hypothesis this notebook cannot test (no tokenizer).
3. **Truncation at the end is a different defect.** It cuts the file short, usually inside a line, and the file comes
   back a few states later; it does not move the window start (5 of 1,183 overlap). Confidence: high for the
   separation. Runs of one state also fit a deletion that is undone at once, so the count is an upper bound for that
   part; cuts that are never restored are not seen at all.
4. **451 snapshots that lack lines after a shortened last line** fit a cut the rule does not catch, but they cannot
   be told from an edit. Confidence: medium.
5. **Truncation at the start is negligible** (29 snapshots, more than half of them windows). Confidence: high under
   this rule.
6. **Capture defects create changes that never happened in about 6 % of stream steps** (2,194): lines added or removed
   at the top or bottom that the developer did not touch. Confidence: high for the count of affected steps. How much
   of each diff is spurious was not measured.

## 5. Implications

- **For capture defects (EDA decision):** the windows (291 snapshots starting mid-line) and the truncated snapshots
  (1,183 at the end, 29 at the start) are capture defects. Steps into or out of them (2,194) do not show the
  developer's edits. Notebook 12 applies this.
- **For targets (DE):** the 578 snapshots that end mid-line against both neighbours, and the 956 steps that touch
  them, are flagged, with the class of section 5. The EDA does not drop them.
- **For y₀:** the 74 groups whose y₀ and S0 differ in window start have a step out of y₀ that is not the developer's
  edit (notebook 10 checks y₀ against both its neighbours).
- **For strata (DE):** report results with and without window streams, because their files are the largest and their
  edits are seen only through the window.
- **Open question for the researcher:** should window streams be kept at all? They are about 1 % of streams, but they
  are the largest files, which may matter for any file-size stratum.
