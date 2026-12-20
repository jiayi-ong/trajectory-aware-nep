# Labeling guide: trajectory segment boundaries (row 46)

**Goal:** decide, for each transition S(i-1) → S(i) in your sheet, whether a new coding activity starts at S(i). Both reviewers label the same rows independently. Don't discuss until both sheets are done.

**Setup:** open `review.html` in a browser next to your label sheet. Orange boxes are the transitions in your sheet; the others are context. Read the whole trajectory before labeling it, because "undone later" only shows up downstream.

## Columns

| Column | What to put |
| --- | --- |
| related (Y/N/unsure) | Are S(i-1) and S(i) the same file and the same piece of work? |
| what changed (short) | e.g. "added null check in parse()", "renamed clean→preprocess", "whole file replaced" |
| undoes earlier change? | Snapshot index it returns to (e.g. `3`), else blank |
| boundary here? (Y/N) | Y if S(i) starts a new segment (rules below) |
| confidence (1-3) | 1 = guess, 2 = fairly sure, 3 = certain |
| apparent intent | What the developer seems to be doing in S(i): fix, extend, refactor, explore, clean up, unrelated |
| notes | Anything odd: empty snapshot, merged files, timestamp looks wrong |

## When to mark a boundary (Y)

- **Different file or unrelated code**: S(i) shares little or nothing with S(i-1) and isn't a refactor of it.
- **New task in the same file**: the developer leaves the region/function they were working on and starts unrelated work (not a continuation of the accepted completion's purpose).
- **Return after a long break *and* a change of focus.** A long gap alone is not enough.

## When NOT to mark a boundary (N)

- **Reversions / abandoned exploration**: code is added and later removed. Same activity; note the index in "undoes earlier change".
- **Refactors**: renames, moving code, reformatting. Large diff, same intent.
- **Incremental growth**: adding the next function of the same feature.
- **Empty snapshot**: mark N and write "empty" in notes. Judge the transition *after* it against the last non-empty state.
- **Long gap, same work**: picking up exactly where they left off.

## Ties and doubt

If you can't tell, pick the more likely answer and set confidence to 1. Use `unsure` in "related" only when you truly can't tell whether the two states are even the same file.

Budget: about 2–3 minutes per transition (60–80 transitions ≈ 2.5–3.5 h).
