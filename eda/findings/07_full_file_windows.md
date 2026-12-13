# 07 · Windows, cut tails and cut heads in the "full" files: findings

Date: 2026-12-11. Notebook: [`notebooks/07_full_file_windows.ipynb`](../notebooks/07_full_file_windows.ipynb).
Tables: `results/07_full_file_windows_*.csv`. Assumptions: `results/07_full_file_windows_assumptions.csv`.

Lead 4 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). **DE 02** is data-engineering notebook 02
(`data_engineering/findings/02_parsing_and_mid_edit_states.md`, branch `feat/jiayi/data-engineering`).

## 1. Question

Is `edit_full_file` (and `outcome_full_file`) always the whole file? Are some snapshots windows, or cut off at the end
or at the start?

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots in 3,546 streams, **all developers**
  (including DE 01's test split).
- Settings fixed before the run:
  - DE 02's cut-tail rule: at least `CUT_TAIL_MIN_LINES` = 5 end lines removed, of which `CUT_TAIL_RESTORE_SHARE` = 90 %
    are restored;
  - `WINDOW_STREAM_SHARE` = 0.5;
  - the comparison group of large ordinary streams: median file of at least `LARGE_FILE_CHARS` = 10,000 characters.
- **Definitions.** A text **starts mid-line** relative to a neighbouring snapshot when its first line is a proper
  suffix of a line the neighbour holds in full. **Ends mid-line** is the mirror test.

## 3. Observations

**No global size cap.** The 10 largest character and byte lengths each belong to one text. The maxima are 75,239
characters and 1,687 lines.

**Windows**
- 290 snapshots (0.77 %) in 88 streams start mid-line relative to a neighbour, and 118 relative to both.
- Their median length is 18.5k characters (10th–90th percentile 10.7k–33.6k), against 4.3k for all snapshots.
- 41 **window streams** (329 snapshots) have at least half of their snapshots starting mid-line. Their median sizes
  range from 0.4k to 46.9k characters, with a median of 20.6k; 3 are below 10k.
- **Window snapshots keep an almost constant length within a stream:**

| Relative length range within a stream | Window streams (41) | Large ordinary streams (379) |
|---|---:|---:|
| 25th percentile | 0.0 % | 7.2 % |
| median | **1.2 %** | 37.5 % |
| 75th percentile | 2.6 % | 74.2 % |

**Cut tails** (DE 02's rule re-derived)
- 546 of 31,411 inner snapshots, in 243 streams (DE 02: 510 in 220). 474 of them have no final newline.
- 1,069 snapshots end mid-line against both neighbours, 358 of them cut tails.
- **0 cut tails start mid-line.** Only 10 snapshots both start and end mid-line.

**Transitions that show changes that never happened**
- 359 stream transitions (1.0 %) cross a moved window start.
- 1,092 go into or out of a cut tail.
- y₀ and S0 differ in window start for 74 of 4,661 groups (median y₀ 18.3k characters).

**Cut heads** (section 6, added 2026-12-13: the mirror of the cut-tail rule, `nep_eda.capture.cut_head`, same settings)
- 4 of 31,411 inner snapshots, in 3 streams. 2 of them also start mid-line (already windows). None is a cut tail.
- 8 stream transitions go into or out of a cut head.

**Windows the mid-line test could miss** (section 7, added 2026-12-13)
- The first line changes in every step of the median window stream, and in no step of the median large ordinary
  stream.
- 66 of the 379 large ordinary streams are as steady in length as window streams (relative range at most 2.58 %). Only
  **2** of them also change their first line in most steps, and they hold 4 snapshots.

## 4. Interpretation

1. **Some "full files" are windows into larger files**: about 1 % of snapshots, concentrated in about 40 streams of
   large files. Each window keeps a nearly constant size while it moves through the file. Confidence: high for
   existence. The neighbour test is a lower bound.
2. **The window budget is not one fixed number of characters, bytes or lines.** It varies between streams from about
   10k to 47k characters. A per-stream or token-based budget is a hypothesis this notebook cannot test (no tokenizer).
3. **Cut tails are a different defect.** They are short captures that are restored next time and do not move the
   window start. DE 02's reading as a capture fault fits. Confidence: high for the separation, because the overlap is
   zero.
4. **Both defects create changes that never happened** in about 4 % of stream transitions (1,451 of 34,194): edits
   at the file's top or bottom that the developer did not make. Confidence: high for the count of affected
   transitions. How much of each diff is spurious was not measured.
5. **Cut heads are negligible** (4 snapshots, 2 of them windows). The capture fault acts at the end of the file.
   Confidence: high for the count under this rule.
6. **The mid-line test finds almost every window stream.** At most 2 small streams that start on a line boundary
   could be missed. Confidence: medium-high. A window that never moves its first line would still be missed, but it
   would also produce no phantom edits at the top.

## 5. Implications for data engineering

- **Add a window flag next to DE 02's cut-tail flag.** They are separate rules. Suggested rule: the snapshot starts
  mid-line relative to a neighbour (section 2). Also flag window streams (section 3).
- **Do not diff across a moved window start.** Either drop those 359 transitions as targets, or diff only the lines
  both windows cover. The second is more work: align, then trim the non-overlapping top and bottom.
- **Treat the 2 cut heads that are not windows like cut tails** (`nep_eda.capture.cut_head`). They are too few to
  need their own handling.
- **Keep DE 02's cut-tail handling.** This notebook reproduces its count to within 7 % with independent code. The
  transitions into and out of cut tails (1,092) should be excluded as targets, as DE 02 proposes.
- **The y₀ → S0 step** (notebook 04's proposed state 0): exclude or trim it for the 74 groups whose y₀ and S0 differ
  in window start.
- **Report results with and without window streams**, because their files are larger and their edits are seen only
  through the window.
- **Open question for the researcher:** should window streams be kept at all? They are 1.2 % of streams, but they are
  the largest files, which may matter for any file-size stratum.
