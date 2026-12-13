# 11 · Redaction placeholders: findings

Date: 2026-12-13. Notebook: [`notebooks/11_redaction.ipynb`](../notebooks/11_redaction.ipynb). Tables:
`results/11_redaction_*.csv`. Assumptions: `results/11_redaction_assumptions.csv`.

Lead 3 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). **DE 01/02** are data-engineering notebooks 01
and 02 (branch `feat/jiayi/data-engineering`).

## 1. Question

Is DECODE's redaction consistent along a file's history? Or does a tag such as `<SECRET>` turn into the literal value
in one snapshot and back in the next, so that a stream step shows an edit that never happened? This is lead 3,
test (a). Tests (b) (snippets) and (c) (a scan for unredacted personal data) are out of scope: the snippets are not
used (notebook 06), and (c) is a privacy review.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots and 34,194 stream transitions,
  **all developers** (including DE 01's test split).
- **Tags:** the 8 in DE's `data_engineering/configs/notebooks.yaml`, plus `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>`.
  These two were **added after the first run**, whose section 1 found them missing from DE's list.
- **Definitions.**
  - Two lines form a **flip** when they differ only where one of them has a tag (`nep_eda.redaction.flip_kind`).
    Each tag stands for any non-empty text.
  - A step's change is read on line multisets (`nep_eda.redaction.classify_change`).
- **Privacy:** every output is a count. No line or value is printed or saved.

## 3. Observations

**Prevalence**
- 7,600 snapshots (20.1 %) hold a tag, in 803 streams of 412 developers. The most common tags are `<SECRET>` (3,331
  snapshots) and `<PRIVATE_PERSON>` (2,389).
- **DE's list misses two tags:** `<PRIVATE_PHONE>` (241 snapshots) and `<PRIVATE_EMAIL>` (23). No other tag of the
  `<PRIVATE_...>` form exists.
- 324 snapshots hold other `<UPPER_CASE>` tokens. Their names were read during the first run but are not reported.
  They are code tokens, for example the column names of a data table.

**Stream steps** (32,840 changed transitions)

| Class | Transitions | Share of changed |
|---|---:|---:|
| no tag in changed lines | 30,692 | 93.5 % |
| tagged line changed for real, no flip | 971 | 3.0 % |
| **flip only** | **11** | **0.03 %** |
| **flip and real change** | **1,166** | **3.6 %** |

- The 1,177 flipping steps lie in 288 streams. They hold 791 tag-to-literal flips, 730 literal-to-tag flips and 63
  changes of tag kind. A flipping step flips a median of 1 line (maximum 12).
- The planning probe (about 820 flipping steps) used a narrower rule for lines with two tags and only 8 tags.

**Copy variants.** All 83 shared snapshots whose copies differ in text (A02.7) are flips.

## 4. Interpretation

1. **Redaction is inconsistent along a file's history.** A value is hidden in one snapshot and shown in the next
   about as often as the reverse. So redaction was applied to each row separately, with a detector that does not
   always fire. Confidence: high for the existence and the order of magnitude.
2. **Flips rarely make a whole step, but they contaminate 3.6 % of changed steps.** Each such step changes a line
   that the developer did not edit. A model cannot predict it. Confidence: medium for the exact count. A tag can hide
   any text, so a real edit of a hidden value also counts as a flip: the count is an upper bound.
3. **The one-line copy variants are redaction differences** (A11.3 holds), as DE 01 read them. Confidence: high.
4. **DE's placeholder list is incomplete.** `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>` occur in 241 and 23
   snapshots.
   Confidence: high.
5. **Redaction is incomplete as well as inconsistent.** Every tag-to-literal flip shows a value that another
   snapshot hides. This notebook does not measure how much personal data is left. Confidence: high that it exists.

## 5. Implications for data engineering

- **Collapse flip-only steps as no edit** (11 steps), like exact repeats.
- **Do not use steps with a flip and a real change as next-edit targets** (1,166). Keep them in the history and
  flag them, so that a sensitivity analysis can add them back.
- **One text per snapshot:** for the 83 copy variants, keep the copy with more tags, i.e. the more redacted one. It
  differs from the other only by redaction.
- **Add `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>` to `redaction_placeholders`** in `data_engineering/configs/notebooks.yaml`
  (used by `nep_data.parsing.neutralize_placeholders`).
- **Returns:** DE 04's near-return margin should skip steps with a flip. A flip and its reversal make a "return"
  that no edit caused (notebook 09 left the redaction part of lead 7 out of scope).
- **Open question for the researcher:** whether to re-redact literals that a neighbouring snapshot hides (replace
  the literal by the tag). That would remove both the fake edit and the exposed value, but it changes the text. It
  is a privacy decision, so this EDA does not commit to it.
