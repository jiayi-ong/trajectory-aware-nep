# 11 · Redaction placeholders: findings

Date: 2026-12-13. Notebook: [`notebooks/11_redaction.ipynb`](../notebooks/11_redaction.ipynb). Tables:
`results/11_redaction_*.csv`. Assumptions: `results/11_redaction_assumptions.csv`.

Lead 3 is in `run_0001.md` §5 (branch `feat/llm-trajectory-analysis`). A list of eight redaction tags is a lead from
the exploratory data engineering.

## 1. Question

Is DECODE's redaction consistent along a file's history? Or does a tag such as `<SECRET>` turn into the literal value
in one snapshot and back in the next, so that a stream step shows an edit that never happened? And for the snapshots
whose copies differ (notebook 02), which copy should be kept? This is lead 3, test (a). Tests (b) (snippets) and (c)
(a scan for unredacted personal data) are out of scope: the snippets are not used (notebook 06), and (c) is a privacy
review.

## 2. Data read

- The raw Parquet files (dataset version `881621221ba0…`), all 37,740 snapshots and 34,194 stream transitions of
  notebook 03's shared-snapshot streams, **all developers**; no split is applied.
- **Tags:** the eight of the lead list, plus `<PRIVATE_PHONE>` and `<PRIVATE_EMAIL>`, which occur in the data.
  Section 1 checks that no other `<PRIVATE_…>` token occurs.
- **Flip rule** (`nep_eda.redaction.flip_kind`), set in the parameters cell committed before the run: one line is the
  other with each tag standing for a hidden value; each hidden value is non-blank and holds no tag; the tagged line
  keeps at least `MIN_FIXED_CHARS` = 3 non-blank characters outside its tags (also 1 and 5). Removed and added lines
  are paired by a maximum matching, so the result does not depend on line order.
- **Privacy:** every output is a count or a tag name. No line or value is printed or saved.

## 3. Observations

**Prevalence**
- 7,600 snapshots (20.1 %) hold a tag, in 803 streams of 412 developers. The most common tags are `<SECRET>` (3,331
  snapshots) and `<PRIVATE_PERSON>` (2,389).
- `<PRIVATE_PHONE>` (241 snapshots) and `<PRIVATE_EMAIL>` (23) are not in the lead list. No other `<PRIVATE_…>`
  token occurs.
- 324 snapshots hold other `<UPPER_CASE>` tokens; they are not treated as tags.

**Stream steps** (32,840 changed transitions)

| Class | Transitions | Share of changed |
|---|---:|---:|
| no tag in changed lines | 30,692 | 93.5 % |
| tagged line changed, no flip | 1,383 | 4.2 % |
| **flip only** | **3** | **0.01 %** |
| **flip and real change** | **762** | **2.3 %** |

- The 765 flipping steps lie in 229 streams. They hold 491 tag-to-literal flips, 500 literal-to-tag flips and 53
  changes of tag kind. A flipping step flips a median of 1 line (maximum 12).
- With `MIN_FIXED_CHARS` 1, 3 and 5: 800, 762 and 728 steps with a flip and a real change; 3 flip-only steps each.

**Snapshots whose copies differ** (83)
- Each copy has one differing line. 9 pairs are flips; in the other 74, the two copies **redact different spans of
  the same line** (each tag of one copy stands for a text of the other that itself holds a tag). All 83 differ only
  in the redaction of one line (A11.3b holds).
- `choose_copy` decides by a neighbouring state for 57, by tag count for 6, and by the earliest copy for 20. In 68,
  both copies hold as many tags in their differing lines.

## 4. Interpretation

1. **Redaction is inconsistent along a file's history.** A value is hidden in one snapshot and shown in the next
   about as often as the reverse. So redaction was applied to each row separately, with a detector that does not
   always fire, nor always on the same span. Confidence: high for the existence and the order of magnitude.
2. **Flips rarely make a whole step, but they touch 2.3 % of changed steps.** Each such step changes a line that the
   developer did not edit. Confidence: medium for the exact count. A tag can hide any text, so a real edit of a
   hidden value also counts as a flip; the rule's limits keep out the easiest false matches, and the count moves by
   about 5 % with them.
3. **The copies of a snapshot differ only in how one line is redacted.** Confidence: high.
4. **Redaction is incomplete as well as inconsistent.** A tag-to-literal flip shows a value that another
   snapshot hides, unless the step is a real edit of the hidden value. This notebook does not measure how much personal data is left. Confidence: high that it exists.

## 5. Implications

- **Redaction labels (EDA decision):** every step carries its redaction class. The 3 flip-only steps show no edit.
- **For targets (DE):** the 762 steps with a flip and a real change hold a line no developer edited. Whether to
  exclude them is DE's choice; notebook 12 gives their size by stratum.
- **One text per snapshot (EDA decision):** for the 83 snapshots whose copies differ, keep the copy that
  `choose_copy` picks: the one a neighbouring state agrees with (57), otherwise the one with more tags in its
  differing line (6), otherwise the earliest (20).
- **The tag list** is the ten tags above.
- **For returns (DE):** a flip and its reversal make a "return" that no edit caused (notebook 09 leaves the redaction
  part of lead 7 out of scope).
- **Open question for the researcher:** whether to re-redact literals that a neighbouring snapshot hides (replace
  the literal by the tag). That would remove both the false edit and the exposed value, but it changes the text. It
  is a privacy decision, so this EDA does not commit to it.
