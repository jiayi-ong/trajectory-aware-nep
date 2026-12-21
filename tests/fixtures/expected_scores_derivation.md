# Hand derivation of `expected_scores.yaml`

Every expected value in `expected_scores.yaml` is derived below by hand from the
metric definitions in `docs/project-context.md` ("Shared notation", metrics 1–5)
and the diff, match and parser policy in spec §7.3 and §8.1–8.4. Section 8 (stable
F1) follows `docs/metric-definitions.md` §3.2 and M6. No package code was run to
produce any of these values.

The only tool used was the pure-Python `lcs_reference` function copied from
`tests/unit/test_matching.py`, run in a Python shell to cross-check the two LCS
lengths of the soft-credit cases (results in section 4). The one fixture
parameter computed with package code is `max_input_tokens` (section 2). It is a
fixture-construction parameter, not an expected score.

After the expected values were written, `pytest tests/integration` was run as the
check. All values agreed on the first run, so no derivation had to be corrected.

The final-review fixes (I1, I2, I4, I6) revised sections 2, 4 and 7, each marked
"Revision" or "fix". The new values were again derived by hand first, and the
integration check agreed on its first run.

## 1. Conventions used in the working

- Line lists follow `split_lines`: split on `"\n"` only, each line keeps its
  `"\n"`, and a last line without `"\n"` is kept as is. `""` has no lines.
- Blocks follow difflib `SequenceMatcher(autojunk=False)` opcodes. Each non-equal
  opcode is one block `(op, [s, e), payload)` with spans in the **current** file:
  insert `[i1, i1)` with the inserted text, delete `[i1, i2)` with the removed
  text, replace `[i1, i2)` with the inserted text. Every edit below is either a
  single contiguous change or changes separated by an unchanged line, and every
  file's lines are distinct (except the blank lines of t3, handled explicitly).
  difflib's first step takes the longest matching run of lines (earliest in a,
  then in b, on ties), so the opcodes are forced.
- `d(a, b)` = sum over non-equal opcodes of removed lines plus added lines. So an
  insert of k lines costs k, a delete of k lines costs k, and a replace of k lines
  by m lines costs k + m.
- `q = L·C·O` with strict full-span `L`, `O = 1[same op]`, and
  `C = 2·LCS/(|a| + |b|)` on the payloads (both empty: 1). If `L = 0` or `O = 0`
  then `q = 0` and `C` is not needed.
- `M` is the maximum one-to-one total. In every example below each predicted span
  equals at most one reference span, so `M` is the sum of the credits of the
  pairs with equal spans and equal ops.
- `J` uses the sets of `line.strip()` of non-blank lines; `J = 1` when both sets
  are empty.
- `EM_h = 1[ŷ = y_h]`, with invalid or missing predictions counted as 0. A row is
  `censored` at h when `available_follow_up = n − 1 − a < h`.
- Prompt framing (§7.3): the prompt ends with the opening fence line, so the raw
  output is `ŷ + "\n" + fence` for a valid prediction. The fence is
  `max(3, longest backtick run in the current file and the kept diffs + 1)`.

## 2. Fixture-construction parameters (not expected scores)

### Fences

Only trajectory t4 contains backticks: every t4 state has the line
`note = "```text"\n`, a run of 3 backticks. Diffs of t4 can contain that line as
context but never a longer run. So every t4 example gets fence
`max(3, 3 + 1)` = `` ```` `` (4 backticks) under both caps. No other trajectory has a
backtick, so every other example gets `max(3, 0 + 1)` = ```` ``` ```` (3 backticks).
The dummy outputs are written for these fences.

### Token budget for the overflow example (item 11)

The dummy counts one character as one token. The lengths below were computed with
`prompts.render_basic_diffs_v1` (with no budget), **only to choose
`max_input_tokens`**:

- The longest full prompt of any example other than t5:0, over both caps, is
  713 characters (t3:2 under cap 3, with both of its diffs kept). Under cap 1 the
  longest is 424 (t2:2).
- The prompt of t5:0 with its current file alone is 1558 characters. t5:0 is
  anchor 0, so it has no diffs under either cap and this is also its full prompt.

`max_input_tokens: 1000` satisfies 713 ≤ 1000 < 1558. Therefore:

- t5:0 is `skipped` with reason `context_overflow` under both caps.
- No other example overflows, and no other example drops a diff, so
  `context_length_used = context_length = min(a + 1, cap)` for every example with
  a record.

Revision (final-review fix I4): prompt diffs now carry the standard
`\ No newline at end of file` marker. Before the fix the longest other prompt was
700 characters (t4:3 under cap 3). The t3 states end without a final newline in
s0 and s2, so the two cap-3 diffs of t3:2 each gained one marker line and t3:2
became the longest at 713. The lengths were re-measured with the same function,
and the bound still holds, so no expected score changed.

## 3. The fixture

Six trajectories, all in split `test`, language `python`. Developers: d1 owns t1
and t2, d2 owns t3 and t5, d3 owns t4 and t6 (3 developers, so 3 bootstrap
clusters). Lengths: t1 has 7 states, t2 4, t3 4, t4 5, t5 2 and t6 2. There are
6 + 3 + 3 + 4 + 1 + 1 = **18 scheduled examples** (one candidate each).

Line names used below (each ends with `\n` unless marked otherwise):

| name | text | name | text |
|---|---|---|---|
| A | `import pandas as pd` | R0 | `from sklearn.linear_model import Ridge` |
| B | `df = pd.read_csv("a.csv")` | R1 | `m = Ridge()` |
| H | `df.head()` | R1b | `m = Ridge(1.0)` |
| N | `df = df.dropna()` | R2 | `m.fit(X, y)` |
| D | `df.describe()` (14 chars with `\n`) | R3 | `p = m.predict(X)` |
| Dp | `df.desc()` (10 chars with `\n`) | R4 | `print(p.mean())` |
| F | `df = df.fillna(0)` | R5 | `print(len(p))` |
| P | `df.plot()` | Xf | `X = X.fillna(0)` |
| G0 | `import pandas as pd` | K0 | `import matplotlib.pyplot as plt` |
| G1 | `df = pd.read_csv("r.csv")` | K1 | `note = "```text"` |
| G1b | `df = pd.read_csv("s.csv")` | K2 | `plt.plot(x, y)` |
| G2 | `n = len(df)` | K2b | `plt.plot(x, y, "o")` |
| Hn | `df.head()` **without** `\n` (9 chars) | K3 | `plt.show()` |
| Hy | `df.head()` with `\n` (10 chars) | K3b | `plt.savefig("a.png")` |
| NL | the empty line `\n` | Kc | `plt.close()` |

States:

- **t1** (d1, `w1/clean.py`): s0 = A B H; s1 = s2 = s3 = A B N H; s4 = A B N D;
  s5 = A B F D; s6 = A B F P.
- **t2** (d1, `w2/model.py`): s0 = R0 R1 R2; s1 = R0 R1 R2 R3;
  s2 = R0 R1b R2 R3 R4; s3 = R0 R1b R2 R3 R4 R5.
- **t3** (d2, `w3/report.py`): s0 = G0 G1 G2 Hn; s1 = G0 G1 G2 Hy;
  s2 = G0 G1b G2 Hn; s3 = G0 G1b G2 Hy NL NL (the file ends in `"\n\n\n"`).
- **t4** (d3, `w4/plot.py`): s0 = K0 K1 K2; s1 = K0 K1 K2 K3;
  s2 = K0 K1 K2b K3; s3 = K0 K1 K2b K3b; s4 = K0 K1 K2b K3b Kc.
- **t5** (d2, `w5/columns.py`): s0 = `import pandas as pd\n`,
  `df = pd.read_csv("wide.csv")\n`, then 37 lines
  `df["cNN"] = df["cNN"].fillna(0)\n` for NN = 01..37 (39 distinct lines);
  s1 = s0 + `df = df.round(2)\n`.
- **t6** (d3, `w6/empty.py`): s0 = s1 = `""`.

### Reference blocks and W per transition

| transition | opcodes (current → next) | reference blocks R | W |
|---|---|---|---|
| t1 s0→s1 | A B equal; insert N at 2; H equal | insert [2,2) `N` | 1 |
| t1 s1→s2, s2→s3 | all equal | none | 0 |
| t1 s3→s4 | A B N equal; replace H by D | replace [3,4) `D` | 2 |
| t1 s4→s5 | A B equal; replace N by F; D equal | replace [2,3) `F` | 2 |
| t1 s5→s6 | A B F equal; replace D by P | replace [3,4) `P` | 2 |
| t2 s0→s1 | R0 R1 R2 equal; insert R3 | insert [3,3) `R3` | 1 |
| t2 s1→s2 | longest run R2 R3 first; R0 equal; replace R1 by R1b; insert R4 at 4 | replace [1,2) `R1b`; insert [4,4) `R4` | 3 |
| t2 s2→s3 | insert R5 at 5 | insert [5,5) `R5` | 1 |
| t3 s0→s1 | G0 G1 G2 equal; replace Hn by Hy (final newline only) | replace [3,4) `"df.head()\n"` | 2 |
| t3 s1→s2 | G0 equal; replace G1 by G1b; G2 equal; replace Hy by Hn | replace [1,2) `G1b`; replace [3,4) `"df.head()"` | 4 |
| t3 s2→s3 | G0 G1b G2 equal; replace Hn by Hy NL NL | replace [3,4) `"df.head()\n\n\n"` (12 chars) | 4 |
| t4 s0→s1 | insert K3 at 3 | insert [3,3) `K3` | 1 |
| t4 s1→s2 | replace K2 by K2b | replace [2,3) `K2b` | 2 |
| t4 s2→s3 | replace K3 by K3b | replace [3,4) `K3b` | 2 |
| t4 s3→s4 | insert Kc at 4 | insert [4,4) `Kc` | 1 |
| t5 s0→s1 | insert `df = df.round(2)\n` at 39 | insert [39,39) | 1 |
| t6 s0→s1 | `""` vs `""`: no opcodes | none | 0 |

For t3 s1→s2, both G0 and G2 are length-1 matches; difflib takes G0 first (earliest
in a), then G2 in the remaining range. Either order gives the same two blocks.

## 4. Per-example derivation, condition cap3

For each example: current x, target y1, the raw dummy output, the parsed ŷ, its
blocks P, the match, D = d(ŷ, y1), J, EM. `follow_up` = n − 1 − a.

### t1:0 — item 1, exact correct
- x = t1 s0 = A B H, y1 = s1 = A B N H. follow_up 6.
- raw = s1 + `"\n```"`; parse: the first complete line equal to the fence is the
  last line; one framing `\n` removed → ŷ = s1. Valid.
- P = insert [2,2) `N` = R. Same span, same op, same payload → C = 1, q = 1. M = 1.
- W = 1, D = d(s1, s1) = 0. J = |{A,B,N,H}| / |{A,B,N,H}| = 1.
- EM_1 = 1. EM_2: y2 = s2 = s1 = ŷ → 1.

### t1:1 — item 2, no-change target, no-change prediction
- x = s1, y1 = s2 = s1, raw = s1 + `"\n```"` → ŷ = s1 = x. Valid.
- P = none, R = none, M = 0. W = 0, D = 0. J = 1. EM_1 = 1; EM_2: y2 = s3 = s1 → 1.

### t1:2 — item 3, no-change target, spurious edit (an anticipation at h = 2)
- x = s2 = A B N H, y1 = s3 = A B N H, raw = s4 + `"\n```"` → ŷ = s4 = A B N D.
- P = replace [3,4) `D` (1 block); R = none; M = 0. This row is in E0 with |P| > 0.
- W = 0, D = d(A B N D, A B N H) = 1 + 1 = 2.
- J: {A,B,N,D} vs {A,B,N,H}: intersection 3, union 5 → 3/5.
- EM_1 = 0. EM_2: y2 = s4 = ŷ → 1.

### t1:3 — item 5, partial edit (soft C)
- x = s3 = A B N H, y1 = s4 = A B N D, ŷ = A B N Dp.
- P = replace [3,4) `"df.desc()\n"` (10 chars); R = replace [3,4) `"df.describe()\n"` (14).
- L = 1, O = 1. LCS: `df.desc` (7) then `()\n` (3) is a subsequence of
  `df.describe()\n`, and all 10 characters of the shorter payload are used, so
  LCS = 10. `lcs_reference` gives 10. C = 2·10/(10 + 14) = 20/24 = **5/6** = q = M.
- W = 2, D = d(A B N Dp, A B N D) = 2.
- J: {A,B,N,Dp} vs {A,B,N,D} → 3/5. EM_1 = 0; EM_2: y2 = s5 = A B F D ≠ ŷ → 0.

### t1:4 — item 6, same span, different op
- x = s4 = A B N D, y1 = s5 = A B F D, ŷ = A B D.
- P: A B equal, then [N, D] vs [D]: D matches, so N is deleted → delete [2,3) `N`.
- R = replace [2,3) `F`. Same span [2,3) so L = 1, but O = 0 → q = 0. M = 0.
- W = 2, D = d(A B D, A B F D) = insert F = 1.
- J: {A,B,D} vs {A,B,F,D} → 3/4. EM_1 = 0; EM_2: y2 = s6 ≠ ŷ → 0.

### t1:5 — item 7, overlapping but unequal span; censored at h = 2
- x = s5 = A B F D, y1 = s6 = A B F P, ŷ = A B P. follow_up = 1.
- P: A B equal, then [F, D] vs [P] has no match → replace [2,4) `P`.
- R = replace [3,4) `P`. Spans [2,4) and [3,4) overlap but differ → L = 0, q = 0. M = 0.
- W = 2, D = d(A B P, A B F P) = insert F = 1.
- J: {A,B,P} vs {A,B,F,P} → 3/4. EM_1 = 0; EM_2 censored (null).

### t2:0 — item 4, wrong edit
- x = t2 s0 = R0 R1 R2, y1 = s1 = R0 R1 R2 R3, ŷ = R0 Xf R1 R2.
- P: longest run R1 R2 first, then R0 equal → insert [1,1) `Xf`.
- R = insert [3,3) `R3`. Different span → q = 0. M = 0, |P| = 1, |R| = 1.
- W = 1. D = d(R0 Xf R1 R2, R0 R1 R2 R3): R1 R2 equal, R0 equal, delete Xf (1),
  insert R3 (1) → 2.
- J: {R0,Xf,R1,R2} vs {R0,R1,R2,R3} → 3/5. EM_1 = 0; EM_2: y2 = s2 ≠ ŷ → 0.

### t2:1 — item 8, empty predicted state
- x = s1 = R0 R1 R2 R3, y1 = s2 = R0 R1b R2 R3 R4.
- raw = `"\n```"`: it does not start with the fence; the closing line starts at index
  1 (after the framing `\n` at index 0) and ends the output → ŷ = `""`. Valid.
- P = delete [0,4) (all of x). R = replace [1,2) `R1b`, insert [4,4) `R4`. No equal
  span → M = 0. |P| = 1, |R| = 2.
- W = 3. D = d("", s2) = insert 5 lines = 5.
- J: A = ∅, B has 5 lines → 0/5 = 0. EM_1 = 0; EM_2: y2 = s3 ≠ "" → 0.

### t2:2 — item 9, unterminated output; censored at h = 2
- x = s2, y1 = s3. raw = R0 + R1b (no line equal to the fence) → invalid,
  `unterminated`. follow_up = 1.
- Reference side only: |R| = 1 (insert [5,5) `R5`), W = 1. P, M, D, J are null.
- EM_1 = 0 (invalid counts as 0, status ok). EM_2 censored.

### t3:0 — item 14a, final-newline-only change
- x = t3 s0 = G0 G1 G2 Hn, y1 = s1 = G0 G1 G2 Hy. raw = s1 + `"\n```"`, which ends
  in `"df.head()\n\n```"`; the closing line is the last line, one `\n` removed →
  ŷ = s1 (ends in one `\n`).
- P = replace [3,4) `"df.head()\n"` = R → q = 1, M = 1.
- W = 2, D = 0. J = 1 (strip makes Hn and Hy the same text). EM_1 = 1;
  EM_2: y2 = s2 ≠ s1 → 0.

### t3:1 — item 14b, final-newline change plus another edit
- x = s1 = G0 G1 G2 Hy, y1 = s2 = G0 G1b G2 Hn, ŷ = G0 G1b G2 Hy (the other edit
  only; the final newline is kept).
- P = replace [1,2) `G1b`. R = replace [1,2) `G1b`, replace [3,4) `"df.head()"`.
  The first pair has equal span, op and payload → q = 1; the second reference
  block has no partner. M = 1, |P| = 1, |R| = 2.
- W = 2 + 2 = 4. D = d(ŷ, s2) = replace Hy by Hn = 2.
- J = 1 (the stripped sets are equal: Jaccard ignores the final newline).
- EM_1 = 0 (the final newline differs). EM_2: y2 = s3 ≠ ŷ → 0.

### t3:2 — item 15, multiple trailing newlines (soft C); censored at h = 2
- x = s2 = G0 G1b G2 Hn, y1 = s3 = G0 G1b G2 Hy NL NL (ends in `"\n\n\n"`).
- ŷ = G0 G1b G2 Hy NL (ends in `"\n\n"`). raw = ŷ + `"\n```"`, which ends in
  `"df.head()\n\n\n```"`. The first two `\n` after `df.head()` are followed by `\n`,
  not by the fence; the third starts the closing line → ŷ as stated. follow_up = 1.
- P: G0 G1b G2 equal, then [Hn] vs [Hy, NL] has no match → replace [3,4)
  `"df.head()\n\n"` (11 chars). R = replace [3,4) `"df.head()\n\n\n"` (12 chars).
- L = 1, O = 1. The predicted payload is a prefix of the reference payload, so
  LCS = 11. `lcs_reference` gives 11. C = 2·11/(11 + 12) = **22/23** = q = M.
- W = 4. D = d(G0 G1b G2 Hy NL, G0 G1b G2 Hy NL NL): the longest matching run is
  the whole 5-line ŷ against the first 5 lines of y1, so the opcodes are equal
  then insert one NL → D = 1.
- J = 1 (blank lines are excluded). EM_1 = 0; EM_2 censored.

### t4:0 — item 16, backtick run in the context (fence 4)
- x = t4 s0 = K0 K1 K2, y1 = s1 = K0 K1 K2 K3. Fence = 4 backticks (section 2).
- raw = s1 + `"\n````"`. The only line equal to the 4-backtick fence is the last;
  K1's 3-backtick run sits inside a line after `"`. ŷ = s1. (Had the parser used a
  3-backtick fence, the last line `` ```` `` would not be a complete line equal to it,
  and the output would be unterminated.)
- P = insert [3,3) `K3` = R → q = 1, M = 1. W = 1, D = 0. J = 1. EM_1 = 1;
  EM_2: y2 = s2 ≠ s1 → 0.

### t4:1 — item 17, generated delimiter collision (scored as is)
- x = s1 = K0 K1 K2 K3, y1 = s2 = K0 K1 K2b K3.
- raw = K0 + K1 + `"````\n"` + K2b + K3 + `"\n````"`. The model generated a line
  equal to the fence right after K1. That line is followed by `\n`, so it closes
  the frame. ŷ = everything before it minus one framing `\n` =
  K0 + `note = "```text"` (K1 without its `\n`).
- Stop cut (final-review fix I1): the dummy reports `stop_reason = stop_string`
  because `"\n````"` occurs in the output. Scoring therefore parses the output cut
  right after the first `"\n````"`, which is the one right after K1. The cut text
  ends in that closing line, so ŷ is the same as above. The stored raw_output is
  unchanged. For every other completed row of the fixture with `stop_string`, the
  first `"\n" + fence` is the final closing line, so the cut changes nothing;
  t2:2 and t4:3 hold no `"\n" + fence` and are recorded as `eos`, so they are not cut.
- P: K0 equal; then [K1, K2, K3] vs [`note = "```text"`] has no equal line (the
  newline differs) → replace [1,4) `'note = "```text"'`. R = replace [2,3) `K2b`.
  Different spans → q = 0. M = 0, |P| = 1, |R| = 1.
- W = 2. D = d(ŷ, s2): K0 equal; replace 1 line by 3 lines → 4.
- J: {K0, K1} vs {K0, K1, K2b, K3} (stripped) → 2/4 = 1/2.
- EM_1 = 0; EM_2: y2 = s3 ≠ ŷ → 0.

### t4:2 — item 10, raise row (failed after max_attempts = 2)
- x = s2, y1 = s3. The dummy raises `DummyExpectedError("dummy expected error")`
  on every attempt; after 2 failed records the status is `failed`, parse status
  `no_prediction`, reason `"DummyExpectedError"`: the exception type only, because the
  message could quote input text; the message stays in the observation records.
  Its batch-mate fails once with it and then completes alone on the retry, so the
  batch-mate's scores are unaffected.
- Reference side only: |R| = 1 (replace [3,4) `K3b`), W = 2. follow_up = 2.
- EM_1 = 0 (status ok); EM_2: y2 = s4 is observed → 0 with status ok.
- Prompt fields (final-review fix I2): each failed attempt rendered its prompt
  before the generate call raised, so the row takes them from the last failed
  record: `context_length_used` = min(2 + 1, 3) = 3 (no diff dropped, section 2)
  and fence = 4 backticks (section 2). `prompt_token_count` is null, because the
  generate call raised before returning any count.

### t4:3 — item 18, missing framing newline; censored at h = 2
- x = s3, y1 = s4. raw = `` ```` `` (the output starts with the fence and ends there)
  → invalid, `missing_framing_newline`. follow_up = 1.
- Reference side only: |R| = 1 (insert [4,4) `Kc`), W = 1. EM_1 = 0; EM_2 censored.

### t5:0 — item 11, context-overflow skip; censored at h = 2
- Skipped under both caps (section 2): `skipped`, `no_prediction`,
  `context_overflow`. The dummy has no row for it; the generator is never called.
- Reference side only: |R| = 1, W = 1. EM_1 = 0; EM_2 censored.

### t6:0 — item 13, empty current file and empty target; censored at h = 2
- x = `""`, y1 = `""`. raw = `"\n```"` → ŷ = `""`. Valid no-change prediction.
- P = none, R = none, M = 0. W = 0, D = 0. J = 1 (both sets empty). EM_1 = 1
  (`"" == ""`); EM_2 censored. This row is in E0 with |P| = 0.

### Item 12, censored EM at h = 2
The last anchor of every trajectory has follow_up = 1 < 2, so EM_2 is censored for
t1:5, t2:2, t3:2, t4:3, t5:0 and t6:0 (6 rows), whatever their validity. The
other 12 rows have EM_2 status ok, including the failed row t4:2 (value 0).

## 5. Pooled values, condition cap3

Statuses: 16 completed, 1 failed (t4:2), 1 skipped (t5:0), 0 missing. Invalid:
t2:2 and t4:3. Valid: 18 − 2 − 2 = **14**. Coverage = 14/18 = **7/9**.

**EM_1.** U_1 = all 18 rows. Hits: t1:0, t1:1, t3:0, t4:0, t6:0 = 5.
EM_1 = **5/18**. Valid only: the 14 valid rows, 5 hits → **5/14**.

**EM_2.** U_2 = the 12 non-censored rows. Hits: t1:0, t1:1, t1:2 = 3.
EM_2 = 3/12 = **1/4**. Valid only: the 12 minus the failed t4:2 = 11 rows → **3/11**.

**Jaccard (macro).** Over the 14 valid rows:
1 (t1:0) + 1 (t1:1) + 3/5 (t1:2) + 3/5 (t1:3) + 3/4 (t1:4) + 3/4 (t1:5) +
3/5 (t2:0) + 0 (t2:1) + 1 (t3:0) + 1 (t3:1) + 1 (t3:2) + 1 (t4:0) + 1/2 (t4:1) +
1 (t6:0) = 7 + 9/5 + 3/2 + 1/2 = 54/5. Mean = (54/5)/14 = **27/35**.

**Edit P/R/F1.** Over the 14 valid rows:
- ΣM = 1 (t1:0) + 5/6 (t1:3) + 1 (t3:0) + 1 (t3:1) + 22/23 (t3:2) + 1 (t4:0)
  = 4 + 5/6 + 22/23 = 4 + (115 + 132)/138 = 4 + 247/138 = **799/138**.
- Σ|P| = t1:0, t1:2, t1:3, t1:4, t1:5, t2:0, t2:1, t3:0, t3:1, t3:2, t4:0, t4:1
  (1 each) = **12**; t1:1 and t6:0 have 0.
- Σ|R| = 1 (t1:0) + 1 + 1 + 1 (t1:3–t1:5) + 1 (t2:0) + 2 (t2:1) + 1 (t3:0) +
  2 (t3:1) + 1 (t3:2) + 1 (t4:0) + 1 (t4:1) = **13**; t1:1, t1:2, t6:0 have 0.
- Precision = (799/138)/12 = **799/1656**. Recall = (799/138)/13 = **799/1794**.
  F1 = 2·(799/138)/(12 + 13) = (799/69)/25 = **799/1725**.

**FIR.** E0 = valid rows with |R| = 0 = {t1:1, t1:2, t6:0}, |E0| = 3. Rows with
|P| > 0: t1:2 → FIR = **1/3**. No-edit prevalence = 3/14 = **3/14** (over the 14
valid rows).

**Work reduction.** E+ = valid rows with W > 0 = the 14 valid rows minus t1:1,
t1:2, t6:0 = 11 rows.
- ΣW = 1 (t1:0) + 2 + 2 + 2 (t1:3–t1:5) + 1 (t2:0) + 3 (t2:1) + 2 (t3:0) +
  4 (t3:1) + 4 (t3:2) + 1 (t4:0) + 2 (t4:1) = **24**.
- ΣD = 0 + 2 + 1 + 1 + 2 + 5 + 0 + 2 + 1 + 0 + 4 = **18**.
- Work reduction = 1 − 18/24 = **1/4**. The package stores the numerator as
  ΣW − ΣD = 6 over the denominator 24. The spurious edit t1:2 (D = 2) has W = 0, so
  it is outside E+; it is visible only through FIR.

### Edit subsets (extra coverage)
- **Wrong edit alone** (t2:0): ΣM = 0, Σ|P| = 1, Σ|R| = 1. Precision 0/1 = 0,
  recall 0/1 = 0, F1 = 0/2 = 0: F1 is 0, not unavailable, because the combined
  denominator is nonzero.
- **cap3 valid rows without t1:1 and t6:0** (the two rows with |P| = |R| = 0):
  ΣM, Σ|P| and Σ|R| are unchanged (799/138, 12, 13), so P, R and F1 are the same as
  above. Rows with no edits on either side do not change pooled F1, and they never
  receive a perfect F1 on their own.

## 6. Pooled values, condition no_change

ŷ = x for all 18 rows; all are `baseline` and valid. Coverage = 18/18 = 1.

**EM_1.** x = y1 for the no-change targets t1:1, t1:2, t6:0 → 3/18 = **1/6**, and
the same valid-only (all 18 rows valid).

**EM_2.** Over the 12 non-censored rows, x = y2 only for t1:1 (s1 = s3). For
example t1:0 has s0 ≠ s2, t1:2 has s2 ≠ s4 and t3:0 has s0 ≠ s2 (G1 vs G1b).
EM_2 = **1/12**, and the same valid-only.

**Jaccard (macro)**, J(x, y1) over all 18 rows:

| example | sets | J |
|---|---|---|
| t1:0 | {A,B,H} vs {A,B,N,H} | 3/4 |
| t1:1, t1:2 | equal | 1, 1 |
| t1:3 | {A,B,N,H} vs {A,B,N,D} | 3/5 |
| t1:4 | {A,B,N,D} vs {A,B,F,D} | 3/5 |
| t1:5 | {A,B,F,D} vs {A,B,F,P} | 3/5 |
| t2:0 | {R0,R1,R2} vs {R0,R1,R2,R3} | 3/4 |
| t2:1 | {R0,R1,R2,R3} vs {R0,R1b,R2,R3,R4}: ∩ = 3, ∪ = 6 | 1/2 |
| t2:2 | 5 lines vs the same 5 plus R5 | 5/6 |
| t3:0 | equal after strip | 1 |
| t3:1 | {G0,G1,G2,H} vs {G0,G1b,G2,H} | 3/5 |
| t3:2 | equal after strip, blank lines dropped | 1 |
| t4:0 | {K0,K1,K2} vs {K0,K1,K2,K3} | 3/4 |
| t4:1 | {K0,K1,K2,K3} vs {K0,K1,K2b,K3} | 3/5 |
| t4:2 | {K0,K1,K2b,K3} vs {K0,K1,K2b,K3b} | 3/5 |
| t4:3 | 4 lines vs the same 4 plus Kc | 4/5 |
| t5:0 | 39 distinct lines vs the same 39 plus one | 39/40 |
| t6:0 | both empty | 1 |

Sum = 5·1 + 3·(3/4) + 6·(3/5) + 1/2 + 5/6 + 4/5 + 39/40
= (600 + 270 + 432 + 60 + 100 + 96 + 117)/120 = 1675/120 = **335/24**.
Mean = (335/24)/18 = **335/432**.

**Edit P/R/F1.** Σ|P| = 0 and ΣM = 0. Σ|R| over all 18 rows = 4 (t1) + 4 (t2:
1 + 2 + 1) + 4 (t3: 1 + 2 + 1) + 4 (t4) + 1 (t5) + 0 (t6) = **17**.
Precision = 0/0 → **unavailable** ("no predicted edit blocks"). Recall = 0/17 = **0**.
F1 = 0/(0 + 17) = **0**.

**FIR.** E0 = {t1:1, t1:2, t6:0}; no prediction has an edit → 0/3 = **0**.
No-edit prevalence = 3/18 = **1/6**.

**Work reduction.** E+ = the 15 rows with W > 0. D = d(x, y1) = W for every row,
so ΣD = ΣW = 1 + 2 + 2 + 2 (t1) + 1 + 3 + 1 (t2) + 2 + 4 + 4 (t3) +
1 + 2 + 2 + 1 (t4) + 1 (t5) = **29**. Work reduction = 1 − 29/29 = **0**
(stored numerator 0, denominator 29).

## 7. Exact-context IDs, cap1 vs cap3

`context_length_used` equals the requested cap:
- Under cap1: every example with a completed or failed record has
  `context_length_used` = 1 (no diffs, no overflow other than t5:0). The failed
  t4:2 takes the value from its last failed record (fix I2, section 4), so it
  also has 1. t5:0 (skipped, no prompt) has a null value, so it is excluded.
- Under cap3: `context_length_used` = min(a + 1, 3), which equals 3 only for
  anchors a ≥ 2: t1:2, t1:3, t1:4, t1:5, t2:2, t3:2, t4:2, t4:3. The failed t4:2
  has 3 from its last failed record. Invalid rows (t2:2, t4:3) have a record and count.

Intersection: **{t1:2, t1:3, t1:4, t1:5, t2:2, t3:2, t4:2, t4:3}** (8 IDs).

Revision (final-review fix I2): before the fix a failed row had a null
`context_length_used`, so t4:2 was silently left out and the set had 7 IDs. Now
t4:2 enters the set and is counted as not valid in both arms.

### Populations of the exact comparison, per metric

`n_base` is the base population of the metric's spec. The em_h1 and em_h2
metrics use all 8 exact IDs. The other metrics use the IDs that are valid in both
arms; this removes the invalid t2:2 and t4:3 and the failed t4:2 (the dummy
outputs, including the raise row, are the same under both caps), leaving the 5 IDs
{t1:2, t1:3, t1:4, t1:5, t3:2}.
`n_common_eligible` is the metric's own eligible set on that base. follow_up
values (section 4): t1:2 = 4, t1:3 = 3, t1:4 = 2, t4:2 = 2, and 1 for the last
anchors t1:5, t2:2, t3:2, t4:3.

| metric | n_base | eligible rows | n_common_eligible |
|---|---|---|---|
| em_h1 | 8 | all 8 have y1 observed | 8 |
| em_h1_valid_only | 5 | all 5 | 5 |
| em_h2 | 8 | not censored: t1:2, t1:3, t1:4, t4:2 (t1:5, t2:2, t3:2, t4:3 are last anchors) | 4 |
| em_h2_valid_only | 5 | not censored: t1:2, t1:3, t1:4 | 3 |
| jaccard_macro | 5 | all valid rows | 5 |
| edit_precision, edit_recall, edit_f1 | 5 | all valid rows | 5 |
| fir | 5 | E0 (\|R\| = 0): t1:2 only | 1 |
| no_edit_prevalence | 5 | all valid rows | 5 |
| work_reduction | 5 | E+ (W > 0): t1:3, t1:4, t1:5, t3:2 (t1:2 has W = 0) | 4 |

### Exclusion counts of the exact comparison (fix I6)

Arm a is cap3 and arm b is cap1. Each arm has 18 scheduled rows.

- `n_excluded_exact_filter` = rows removed by the exact-context filter =
  18 − 8 = **10** for every metric (the same 10 IDs in both arms, since the
  schedules are equal).
- `n_excluded_not_valid_a` and `n_excluded_not_valid_b` = rows among the 8 exact
  IDs that are not valid in that arm. In cap3: t2:2 (invalid, unterminated), t4:2
  (failed), t4:3 (invalid, missing framing newline) = **3**. In cap1 the dummy
  outputs are the same, t4:2 fails the same way and t4:3 has the same 4-backtick
  fence, so also **3**. They are counted only for metrics with a "valid" base
  population (em_h*_valid_only, jaccard, edit, fir, no_edit_prevalence,
  work_reduction). For em_h1 and em_h2 they are **0**, because those metrics keep
  invalid rows (counted as misses).
- `n_excluded_ineligible` = n_base − n_common_eligible: em_h1 0, em_h1_valid_only 0,
  em_h2 8 − 4 = 4, em_h2_valid_only 5 − 3 = 2, jaccard and edit 0, fir 5 − 1 = 4,
  no_edit_prevalence 0, work_reduction 5 − 4 = 1.

Check: for a "valid" metric, 10 (filter) + 3 (not valid in either arm; the same
3 rows in both) + 5 (base) = 18, and for em_h1 / em_h2, 10 + 8 = 18.

The old columns n_excluded_a = n_excluded_b = 18 − n_common_eligible were always
equal and did not say where rows went, so they were replaced.

The dummy outputs and the parser are the same in both arms, and so are the
references. Every paired difference cap3 − cap1 is therefore exactly 0 where it is
available.

## 8. Stable F1 at k = 3 (`stable_f1_k3`)

This section follows `docs/metric-definitions.md` §3.2 (`retention_v1`) and M6,
with k = 3 and `gap_allowance` = 0. A reference block r ∈ R = E(x, y1) is
**stable** when it is present (ρ(r, h) = 1) at every h = 1, 2, 3. ρ(r, 1) = 1 by
construction (§3.3). The predicted blocks P are the ones in section 4.

Rules used in the working:

- Each later state y_h is aligned with the anchor x, not with the state before it.
  Every fixture line is distinct, so the aligned lines are the unchanged ones.
- A line of y_h with no aligned anchor line has region (a, b): the anchor indices
  of the nearest aligned lines above and below (−1 and n at the file ends). It is
  at the block's site when its gaps [a+1, b] overlap the site. An insert at g
  has site [g, g]; a replace of x[s:e] has site [s, e].
- ρ = (retained added lines + retained removed lines) / (added + removed). An added
  line is retained when it is among the unaligned lines at the site. A removed
  anchor line is retained while it stays unaligned.
- Status: a row without a valid prediction is `unavailable`, whatever its
  follow-up. A valid row with F = n − 1 − a < 3 is `censored`. Every other row is
  `ok`.

### Statuses, condition cap3

- `ok` (8 rows, valid with F ≥ 3): t1:0 (F = 6), t1:1 (5), t1:2 (4), t1:3 (3),
  t2:0 (3), t3:0 (3), t4:0 (4), t4:1 (3).
- `censored` (6 rows, valid with F < 3): t1:4 (2), t1:5 (1), t2:1 (2), t3:1 (2),
  t3:2 (1), t6:0 (1).
- `unavailable` (4 rows, no valid prediction): t2:2 (invalid), t4:2 (failed),
  t4:3 (invalid), t5:0 (skipped).

### Per anchor, condition cap3

✓ means present (ρ = 1) and ✗ absent. "Credit" is M(P, R^(3)). After the table was
written, `nep_eval.retention.is_present` was run on the same blocks and states as
the check, and then `pytest tests/integration`. Both agreed with every entry on the
first run.

| anchor | \|R\| | block of R | y1 | y2 | y3 | \|R^(3)\| | \|P\| | credit | reason |
|---|---|---|---|---|---|---|---|---|---|
| t1:0 | 1 | insert [2,2) `N` | ✓ | ✓ | ✓ | 1 | 1 | 1 | y2 = y3 = s1 keep N between B and H; P = R, so q = 1 |
| t1:1 | 0 | none | | | | 0 | 0 | 0 | no-change target and no-change prediction |
| t1:2 | 0 | none | | | | 0 | 1 | 0 | no-change target; the spurious block counts in \|P\| only |
| t1:3 | 1 | replace [3,4) `H`→`D` | ✓ | ✓ | ✗ | 0 | 1 | 0 | D survives the adjacent N→F at y2, then is replaced by P at y3 |
| t2:0 | 1 | insert [3,3) `R3` | ✓ | ✓ | ✓ | 1 | 1 | 0 | R3 stays after R2 while R1b, R4 and R5 arrive; P is at another span |
| t3:0 | 1 | replace [3,4) `Hn`→`Hy` | ✓ | ✗ | ✓ | 0 | 1 | 0 | y2 drops the final newline again; with no gap allowed, y3 cannot restore it |
| t4:0 | 1 | insert [3,3) `K3` | ✓ | ✓ | ✗ | 0 | 1 | 0 | K3 survives the adjacent K2→K2b at y2, then becomes K3b at y3 |
| t4:1 | 1 | replace [2,3) `K2`→`K2b` | ✓ | ✓ | ✓ | 1 | 1 | 0 | K2b stays while K3→K3b and Kc follow; P = replace [1,4) is at another span |

Working for the anchors whose later states change the file:

- **t1:3.** x = s3 = A B N H. y2 = s5 = A B F D: only A and B align, so N and H
  are unaligned. F and D have region (1, 4), gaps [2, 4], which overlap the site
  [3, 4]. Added: D is among {F, D}, retained. Removed: H stays unaligned, retained.
  ρ = 2/2. At y3 = s6 = A B F P the unaligned lines are {F, P}, so D is lost and
  ρ = (0 + 1)/2 = 1/2.
- **t2:0.** x = s0 = R0 R1 R2. y2 = s2 = R0 R1b R2 R3 R4: R0 and R2 align. R1b has
  region (0, 2), gaps [1, 2], which is not the site [3, 3]. R3 and R4 have region
  (2, 3), gaps [3, 3], which is the site. Added: R3 is among {R3, R4}, so ρ = 1.
  y3 = s3 adds R5 below R4, which is also at gaps [3, 3], so ρ = 1.
- **t3:0.** x = s0 = G0 G1 G2 Hn. y2 = s2 = G0 G1b G2 Hn: the run G2 Hn aligns,
  so the removed anchor line Hn (index 3) is aligned again, and its removal is
  lost. The only unaligned line, G1b, has gaps [1, 2], so Hy is not at the site
  [3, 4]. ρ = 0/2. At y3 = s3 = G0 G1b G2 Hy NL NL, Hn is unaligned again, and Hy,
  NL, NL have region (2, 4), gaps [3, 4]. Both sides are retained, so ρ = 1. With
  `gap_allowance` = 0, a block absent at y2 is not stable.
- **t4:0.** x = s0 = K0 K1 K2. y2 = s2 = K0 K1 K2b K3: K0 and K1 align. K2b and K3
  have region (1, 3), gaps [2, 3], which overlap the site [3, 3]. K3 is among them,
  so ρ = 1. At y3 = s3 the unaligned lines are {K2b, K3b}, so ρ = 0.
- **t4:1.** x = s1 = K0 K1 K2 K3. y2 = s3 = K0 K1 K2b K3b: K0 and K1 align. K2b
  and K3b have region (1, 4), gaps [2, 4], which overlap the site [2, 3]. Added:
  K2b is retained. Removed: K2 stays unaligned. ρ = 2/2. y3 = s4 adds Kc in the
  same region, and nothing else changes, so ρ = 1.

### Pooled values, condition cap3

Over the 8 `ok` rows:

- ΣM = 1 (t1:0), with every other credit 0.
- Σ|P| = 7 (1 for each ok row except t1:1).
- Σ|R^(3)| = 3 (t1:0, t2:0, t4:1).
- Σ|R| = 6 (1 for each ok row except t1:1 and t1:2).

So stable precision = 1/7, stable recall = 1/3, stable F1 = 2·1/(7 + 3) = **1/5**,
and stable-reference prevalence = 3/6 = **1/2**. Each output has n_eligible = 8.

### Pooled values, condition no_change

ŷ = x for every row, and every row is valid. The `ok` rows are the same 8 anchors,
because the status depends only on F once the row is valid. The references do not
depend on the prediction, so Σ|R^(3)| = 3 and Σ|R| = 6 as in cap3.

- P = ∅ for every row, so ΣM = 0 and Σ|P| = 0.
- Stable precision = 0/0: **unavailable** (no predicted blocks).
- Stable recall = 0/3 = **0**, and stable F1 = 0/(0 + 3) = **0**.
- Stable-reference prevalence = 3/6 = **1/2**. Each output has n_eligible = 8.

### Why block identity was rejected

A rule that counts r as stable only when the identical block (op, start, end,
payload) appears in E(x, y_h) misreads an adjacent follow-up edit. For t2:0,
E(x, y2) with x = R0 R1 R2 and y2 = R0 R1b R2 R3 R4 holds the single block
insert [3,3) `R3 R4`, because diff_v1 merges the two inserted lines. That block is
not identical to insert [3,3) `R3`, so block identity calls R3 transient. The
developer kept R3 and added R4 right below it. ρ compares lines at the site, finds
R3, and counts it as stable.
