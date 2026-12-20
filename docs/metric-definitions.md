# NEP metric definitions

Status: draft for review, 2026-12-11. This file is the single source of truth for the 20 candidate metrics assessed in `metric-assessment/`. The code in `src/nep_eval/metrics/` and `src/nep_eval/retention.py` implements these definitions. Each docstring there points back to a section of this file.

The first report uses a subset of these metrics, with stable F1 at k = 4: see [`metric-assessment/decisions/2026-12-20-report-metric-set.md`](../metric-assessment/decisions/2026-12-20-report-metric-set.md).

The first ten metrics (M1–M10) come from `docs/project-context.md`, section "Evaluation metrics". The other ten (A1–A10) come from the internal metric explorer (`data/nep-metric-explorer.html`, not tracked in git). The explorer works on discrete, hand-labelled edit sites. This file restates every metric on real file text, using the line diff, matching and retention rules below. Where a restatement departs from its source, the entry says so.

These are offline measurements of text agreement with observed developer states. They do not measure functional correctness, developer intent or time saved (`docs/nep-evaluation.md`, section 1).

## 1. Notation

| Symbol | Meaning |
|---|---|
| $x$ | The anchor state: the code the model sees last. Also written $y_0$. |
| $\hat y$ | The predicted next state. It is missing when the output is missing or invalid. |
| $y_h$ | The observed state $h$ recorded steps after the anchor, for $h = 1, \dots, F$. |
| $F$ | The number of observed future states after the anchor (the follow-up length). |
| $V$ | 1 if the prediction is valid (parsed into a code state), else 0. |
| $E(a, b)$ | The edit blocks from state $a$ to state $b$ under `diff_v1` (section 2.1). |
| $P = E(x, \hat y)$ | The predicted edit blocks. |
| $R = E(x, y_1)$ | The immediate reference blocks. |
| $R_j = E(x, y_j)$ | The reference blocks from the anchor to the state at offset $j$. |
| $d(a, b)$ | Line work: removed plus added lines over all `diff_v1` changes from $a$ to $b$. A replaced line counts twice. |
| $q(p, r)$ | Match credit between predicted block $p$ and reference block $r$, in $[0, 1]$. |
| $M(P, R)$ | The largest total credit over one-to-one pairings of $P$ and $R$ (section 2.2). |
| $\rho(b, h)$ | The fraction of block $b$'s line effects still present at $y_h$ (section 3). |
| $c_j$ | Cumulative line work since the anchor: $c_j = \sum_{\ell=1}^{j} d(y_{\ell-1}, y_\ell)$, with $c_0 = 0$. |
| $u_j$ | Line work since the immediate target: $u_j = c_j - c_1$, so $u_1 = 0$. |

Offsets count recorded states, not elapsed time. `docs/nep-evaluation.md` writes the persistence requirement as $q$. This file follows `docs/project-context.md` and writes it as $k$, which counts the immediate target: $k = 2$ means the target and one following state.

## 2. Shared rules

### 2.1 Edit blocks (`diff_v1`, existing)

`nep_eval.diffs.extract_blocks` splits both states into lines (keeping line ends) and runs `difflib.SequenceMatcher(autojunk=False)`. Each non-equal opcode becomes one block:

- An **insert** has a zero-width span at gap $g$ (between anchor lines $g-1$ and $g$) and a payload of inserted lines.
- A **delete** has span $[s, e)$ and a payload of the removed lines.
- A **replace** has span $[s, e)$ and a payload of the new lines. Its removed lines are $x[s{:}e]$.

SequenceMatcher is a heuristic. It does not promise a shortest edit script, and adjacent changes can merge into one block. Lines are compared exactly, so whitespace, indentation and line ends all count.

### 2.2 Match credit and assignment

$M(P, R)$ is the largest total credit over one-to-one pairings. It is computed with `scipy.optimize.linear_sum_assignment` (`nep_eval.matching.max_one_to_one`). A predicted block can earn credit against at most one reference block.

| Rule | Credit $q(p, r)$ | Used by |
|---|---|---|
| `match_v1` (existing) | $L \cdot C \cdot O$. $L = 1$ only for an identical span $[s, e)$. $O = 1$ only for the same operation. $C = 2\,\mathrm{LCS}(a, b) / (\lvert a \rvert + \lvert b \rvert)$ on the exact payload characters. | M3, M6, M7, A9 |
| `match_location_v1` (new) | $L$ only | A1 |
| `match_content_v1` (new) | $C$ only, whatever the site or operation | A2 |

Content credit is 1 when both payloads are empty and 0 when exactly one is empty.

### 2.3 Statuses, populations and pooling

Each metric produces evidence rows, one per example or one per block. Every row has a `status`:

- `ok`: the row enters the pooled value.
- `censored`: the follow-up ended before the outcome could be known. This is not a failure and not evidence of instability.
- `unavailable`: the definition does not apply. The row records a `reason`, for example "no valid prediction" or "no predicted blocks".

Populations:

- **Scheduled.** Every example. A missing or invalid prediction counts as a miss. Used by M1, A5 and A10.
- **Valid.** Examples with $V = 1$. Coverage (A10) is always reported next to these metrics, so conditioning on validity stays visible.
- **Complete window.** Valid examples whose follow-up covers the whole window the metric looks at. Every window metric uses this population for its primary value, so that short traces don't drop non-hits while keeping hits. An "available follow-up" variant is a separately labeled diagnostic.

Pooling:

- **Micro (ratio of sums).** Numerators and denominators are summed over the population before dividing. This is the default.
- **Macro (mean of example values).** Used only where the source definition uses it (M2, M7, M9), and labeled as macro.
- An empty denominator gives an unavailable pooled value with a reason, never 0 or 1 (`nep_eval.metrics.common.ratio`).

## 3. Retention: $\rho$ (`retention_v1`)

All temporal metrics depend on one question: is a block's effect still present in a later state? `retention_v1` answers it in **anchor coordinates**. Every later state is diffed against the anchor, not against the state before it. A block's location then stays fixed in the anchor's line numbering, however much code is added or removed elsewhere (`docs/nep-evaluation.md` 5 and 7.3; `docs/project-context.md`, "Shared notation").

### 3.1 Alignment

For a later state $y_h$:

1. Split $x$ and $y_h$ into lines with `split_lines`.
2. Run `SequenceMatcher(None, x_lines, y_lines, autojunk=False).get_matching_blocks()`. This is the matcher `diff_v1` uses. It gives the set of aligned pairs $(i, j)$: anchor line $i$ survives as line $j$ of $y_h$.
3. A line of $y_h$ with no aligned anchor line is an **unaligned line**. Its **region** is $(a, b)$:
   - $a$ is the anchor index of the nearest aligned line above it, or $-1$ at the file start.
   - $b$ is the anchor index of the nearest aligned line below it, or $n$ (the anchor's line count) at the file end.
   - An unaligned line with region $(a, b)$ could have been inserted at any anchor gap $g$ with $a < g \le b$.

### 3.2 Which lines of a block are retained

Each block covers an interval of anchor gaps, called its **site**:

- An insert at gap $g$ has site $[g, g]$.
- A delete or replace of $x[s{:}e]$ has site $[s, e]$.

An unaligned line of $y_h$ is **at the site** if its possible gaps $[a+1, b]$ overlap the block's site.

- **Added side** (insert and replace). The block's new lines are compared with the unaligned lines at the site, in order, using a line-level longest common subsequence. A fixed tie-break keeps the result deterministic: on ties, the earliest predicted line takes the earliest candidate. Each new line is marked retained or not.
- **Removed side** (delete and replace). Anchor line $i \in [s, e)$ is retained while it stays unaligned in $y_h$, that is, while it stays removed.

Then

$$
\rho(b, h) = \frac{\text{retained added lines} + \text{retained removed lines}}{\text{added lines} + \text{removed lines}}.
$$

A block is **present** at $h$ when $\rho(b, h) = 1$.

### 3.3 Properties and declared limits

- A reference block $r \in E(x, y_j)$ has $\rho(r, j) = 1$ by construction, because it comes from the same alignment. The unit tests check this.
- Identical text elsewhere in the file does not count, because only lines at the site are compared.
- If the developer deletes the anchor lines next to an insertion, the region widens, so the insertion is still found.
- A partly edited line counts as lost, because lines are compared exactly.
- A **move** is seen as a delete plus an insert. If a removed anchor line comes back elsewhere, the matcher may align it to the new copy, and the deletion then counts as lost. This is not supported as its own operation. P8 measures how often it misleads.
- With repeated text, the matcher can align an anchor line to an identical line elsewhere. P8 measures this too.
- A final line without a newline differs from the same line with one, because lines keep their line ends. The simulator always ends files with a newline, which keeps this case out of the assessments.

### 3.4 Clocks

- **Snapshot clock.** The offset $h$.
- **Work clock.** $c_j$ (work since the anchor) and $u_j$ (work since the immediate target), built from $d$. A duplicate capture adds no work, so a work-clock quantity doesn't change when duplicate snapshots are inserted. A snapshot-clock quantity can.

## 4. Metric entries

Each entry uses the same fields. **Key** is the registry key. **Direction** says whether higher or lower is better, or "descriptive" when no direction is claimed. **Conditional** names the subpopulation the value depends on, if any.

### Immediate accuracy

#### M1. Full-state exact match at offset $h$

- **Key / version:** `exact_match` / `em_v1`. **Family:** immediate.
- **Question:** Is the predicted file exactly the file observed $h$ steps later?
- **Formula:** $EM_h = \frac{1}{\lvert U_h \rvert} \sum_{i \in U_h} V_i \, \mathbf{1}[\hat y_i = y_{i,h}]$, with $U_h = \{i : F_i \ge h\}$.
- **Population and status:** scheduled. Censored if $F < h$. An invalid prediction counts as 0. A valid-only rate is reported separately, labeled as such.
- **Parameters:** $h = 1$. P6 varies $h$.
- **Direction:** higher. **Conditional:** no.
- **Source:** project-context M1.
- **Failure modes:** no partial credit. Valid alternative edits count as misses. Returning the anchor unchanged scores perfectly on every no-edit target, so EM rises with no-edit prevalence.

#### M2. Whole-file line Jaccard

- **Key / version:** `line_jaccard` / `jaccard_v1`. **Family:** immediate.
- **Question:** How much line text do the predicted file and the next file share?
- **Formula:** $J_i = \lvert A_i \cap B_i \rvert / \lvert A_i \cup B_i \rvert$, where $A_i$ and $B_i$ are the sets of unique, trimmed, non-blank lines of $\hat y_i$ and $y_{i,1}$. $J_i = 1$ when both sets are empty. Macro mean over the population.
- **Population and status:** valid.
- **Direction:** higher. **Conditional:** no.
- **Source:** project-context M2.
- **Failure modes:** unchanged code dominates it, and it ignores line order and repeats. It is kept as a **negative control**: P2 and P3 show the score barely moving when the edit is placed in the wrong spot, and P4 shows it moving when unchanged code is added.

#### M3. Joint edit precision, recall and micro-F1

- **Key / version:** `edit_f1` / `match_v1`. **Family:** immediate.
- **Question:** Does the prediction make the right change (the right text, in the right place, with the right operation)?
- **Formula:** $\mathrm{Precision} = \frac{\sum M(P_i, R_i)}{\sum \lvert P_i \rvert}$, $\mathrm{Recall} = \frac{\sum M(P_i, R_i)}{\sum \lvert R_i \rvert}$, $\mathrm{F1} = \frac{2 \sum M(P_i, R_i)}{\sum \lvert P_i \rvert + \sum \lvert R_i \rvert}$, with $q = L \cdot C \cdot O$.
- **Population and status:** valid. Each pooled value is unavailable when its denominator is 0. A row where both $P$ and $R$ are empty adds nothing, so correct abstention never earns a perfect F1.
- **Direction:** higher. **Conditional:** no.
- **Source:** project-context M3.
- **Failure modes:** strict location gives no credit to an edit one line away. Block boundaries depend on the diff heuristic.

#### A1. Location-only edit F1

- **Key / version:** `location_f1` / `match_location_v1`. **Family:** immediate diagnostic.
- **Question:** Did the prediction find the place the developer edited, whatever text it put there?
- **Formula:** as M3, with $q = L$ (identical span).
- **Population and status:** valid. Unavailable on an empty denominator.
- **Direction:** higher. **Conditional:** no.
- **Source:** explorer, "Location-only edit F1". It is restated with `diff_v1` spans in place of the explorer's labelled sites.
- **Failure modes:** it is blind to content by design. Strict location means one line of drift scores 0. No tolerance variant is assessed.

#### A2. Content-only edit F1

- **Key / version:** `content_f1` / `match_content_v1`. **Family:** immediate diagnostic.
- **Question:** Did the prediction contain the right changed text, wherever it put it?
- **Formula:** as M3, with $q = C$ for every pair, whatever the site or operation.
- **Population and status:** valid. Unavailable on an empty denominator.
- **Direction:** higher. **Conditional:** no.
- **Source:** explorer, "Content-only edit F1". Credit uses exact LCS, as in `match_v1`, not the explorer's SequenceMatcher-style run matching.
- **Failure modes:** it is blind to site by design. Generic lines such as `return x` can earn credit between unrelated blocks; this is not measured separately.

Reading M3, A1 and A2 together separates the kinds of miss. A high A1 with a low A2 means the right place with the wrong text. A high A2 with a low A1 means the right text in the wrong place.

### Intervention and harm

#### M4. False-intervention rate

- **Key / version:** `fir` / `fir_v1`. **Family:** intervention.
- **Question:** When the developer makes no next edit, how often does the model propose one?
- **Formula:** $\mathrm{FIR} = \frac{\sum_{i \in E_0} \mathbf{1}[\lvert P_i \rvert > 0]}{\lvert E_0 \rvert}$, with $E_0 = \{i : V_i = 1, \lvert R_i \rvert = 0\}$.
- **Population and status:** $E_0$. Unavailable if $E_0$ is empty. No-edit prevalence $\lvert E_0 \rvert / \lvert \text{valid} \rvert$ is reported with it.
- **Direction:** lower. **Conditional:** on a no-edit target.
- **Source:** project-context M4.
- **Failure modes:** a model that never acts scores a perfect 0. It counts how often harm happens, not how large it is (see A3).

#### A3. Unnecessary lines on no-edit targets

- **Key / version:** `unnecessary_lines` / `unnecessary_v1`. **Family:** intervention.
- **Question:** When the developer makes no next edit, how many lines does the prediction change for nothing?
- **Formula:** $\frac{1}{\lvert E_0 \rvert} \sum_{i \in E_0} d(\hat y_i, y_{i,1})$. On $E_0$, $y_{i,1}$ equals $x_i$ line for line, so this is the line work needed to undo the prediction.
- **Population and status:** $E_0$, as M4. Unavailable if $E_0$ is empty.
- **Direction:** lower. **Conditional:** on a no-edit target.
- **Source:** explorer, "Unnecessary lines on no-edit targets".
- **Failure modes:** a mean of counts, so a few very large interventions can dominate it.

#### A10. Prediction coverage

- **Key / version:** `coverage` / `coverage_v1`. **Family:** reliability.
- **Question:** How often does the model return a usable prediction?
- **Formula:** $\sum_i V_i / \lvert \text{scheduled} \rvert$. A valid prediction that leaves the anchor unchanged counts as covered.
- **Population and status:** scheduled.
- **Direction:** higher. **Conditional:** no.
- **Source:** explorer, "Prediction coverage"; nep-evaluation 6.
- **Failure modes:** it says nothing about quality. Its value is that it shows when valid-population metrics compare two models on different subsets of examples (P5).

### Remaining work

#### M5. Pooled remaining-work reduction

- **Key / version:** `work_reduction` / `work_v1`. **Family:** work.
- **Question:** Across edit targets, how much of the needed line work does the prediction remove?
- **Formula:** $1 - \frac{\sum_{i \in E_+} d(\hat y_i, y_{i,1})}{\sum_{i \in E_+} d(x_i, y_{i,1})}$, with $E_+ = \{i : V_i = 1, d(x_i, y_{i,1}) > 0\}$.
- **Population and status:** $E_+$. Unavailable if $E_+$ is empty.
- **Direction:** higher. A value of 1 removes all work, and a negative value adds work. **Conditional:** on an edit target.
- **Source:** project-context M5.
- **Failure modes:** large edits weigh more. Net pooling lets gains on some examples hide harm on others (see A4). It is a proxy for text editing, not measured effort.

#### A4. Worsening rate

- **Key / version:** `worsening_rate` / `worsening_v1`. **Family:** work.
- **Question:** On how many edit targets does the prediction leave more work than doing nothing would?
- **Formula:** $\frac{1}{\lvert E_+ \rvert} \sum_{i \in E_+} \mathbf{1}\left[d(\hat y_i, y_{i,1}) > d(x_i, y_{i,1})\right]$. A tie counts as not worse.
- **Population and status:** $E_+$, as M5.
- **Direction:** lower. **Conditional:** on an edit target.
- **Source:** explorer, "Rework worsening rate".
- **Failure modes:** it ignores how much worse. Read it together with M5.

### Persistence and future alignment

#### M6. Stable next-edit micro-F1

- **Key / version:** `stable_f1` / `stable_v1` (uses `retention_v1`, `match_v1`). **Family:** persistence.
- **Question:** Does the prediction recover the parts of the next edit that last, without proposing extra changes?
- **Formula:** $R^{(k)}_i = \{ r \in R_i : \rho_i(r, h) = 1 \text{ for every } h = 1, \dots, k \}$, and
  $\mathrm{StableF1}_k = \frac{2 \sum M(P_i, R^{(k)}_i)}{\sum \lvert P_i \rvert + \sum \lvert R^{(k)}_i \rvert}$.
  All predicted blocks stay in the precision denominator, including transient ones.
- **Population and status:** valid, with $F \ge k$. Censored otherwise. Unavailable on an empty denominator. Reported with stable precision, stable recall, and stable-reference prevalence $\sum \lvert R^{(k)} \rvert / \sum \lvert R \rvert$.
- **Parameters:** $k = 2$; `gap_allowance` $= 0$. With `gap_allowance = 1`, a block may be absent at one offset in $2, \dots, k-1$, but must be present at $h = k$. That is the explorer's gap variant, which P7 tests.
- **Direction:** higher. **Conditional:** no.
- **Source:** project-context M6; nep-evaluation 7.2.
- **Failure modes:** it depends on the snapshot clock, so duplicate captures make edits look more stable (P7). Reference stability is decided without looking at the prediction, as nep-evaluation 7.2 requires.

#### M7. Durable future edit F1 (Future@W)

- **Key / version:** `future_at_w` / `future_v1` (uses `retention_v1`, `match_v1`). **Family:** future alignment.
- **Question:** Does the prediction match a lasting change that the developer makes at some point in the next $W$ snapshots?
- **Formula:** for $j = 1, \dots, W$, let $R^{(k)}_{i,j} = \{ r \in R_{i,j} : \rho_i(r, j + \ell) = 1 \text{ for } \ell = 0, \dots, k-1 \}$, and
  $f_i(j) = \frac{2 M(P_i, R^{(k)}_{i,j})}{\lvert P_i \rvert + \lvert R^{(k)}_{i,j} \rvert}$. Then $\mathrm{Future}_i@W = \max_j f_i(j)$ over the defined $f_i(j)$, and the pooled value is the macro mean.
- **Population and status:** complete window: valid, with $F \ge W + k - 1$. Censored otherwise. Unavailable if every $f_i(j)$ is undefined.
- **Parameters:** $W = 3$, $k = 2$.
- **Direction:** higher. **Conditional:** no.
- **Source:** project-context M7; nep-evaluation 7.4.
- **Failure modes:** it is optimistic by design (a maximum), and it never decreases as $W$ grows. It is a macro mean, not pooled micro-F1.

#### A5. Exact match within $H$

- **Key / version:** `exact_within` / `exact_within_v1`. **Family:** future alignment.
- **Question:** Does the whole predicted file appear exactly at some point in the next $H$ snapshots?
- **Formula:** $\max_{1 \le j \le H} V_i \, \mathbf{1}[\hat y_i = y_{i,j}]$, pooled as a mean.
- **Population and status:** scheduled with $F \ge H$ (complete window). Censored otherwise. The row still records `early_hit` when a hit appears before a short trace ends, so P6 can measure how much excluding those rows matters. An invalid prediction counts as 0.
- **Parameters:** $H = 3$.
- **Direction:** higher. **Conditional:** no.
- **Source:** explorer, "Exact match anywhere within H". The explorer counts an early hit in a short trace as settled. Here the primary value uses the complete window instead, matching the rule in 2.3.
- **Failure modes:** no partial credit, it never decreases as $H$ grows, and the no-change prediction scores a hit whenever the developer pauses.

#### A9. Terminal edit alignment

- **Key / version:** `terminal_f1` / `terminal_v1` (uses `match_v1`). **Family:** endpoint alignment.
- **Question:** Does the prediction make the edits that separate the anchor from the last observed state?
- **Formula:** pooled joint micro-F1 as M3, with $R_{i,T} = E(x_i, y_{i,F_i})$ in place of $R_i$.
- **Population and status:** valid. Unavailable on an empty denominator. The distribution of $F$ is reported with it, because how far away the endpoint lies differs between examples.
- **Direction:** higher. **Conditional:** no.
- **Source:** explorer, "Terminal alignment". **Departure:** the explorer uses whole-file line Jaccard against the last state. That measure is dominated by unchanged code (see M2), so this file uses anchor-relative edit F1 instead.
- **Failure modes:** the last observed state is where the recording ends, not a confirmed final program (nep-evaluation 7.8). When $F = 1$ it equals immediate F1 for that row.

### Anticipation

#### M8. Durable anticipation lead

- **Key / version:** `lead` / `lead_v1` (uses `retention_v1`). **Family:** anticipation. **Unit:** predicted block.
- **Question:** For each predicted block, how many snapshots pass before the developer makes it and keeps it?
- **Formula:** $\mathrm{Lead}_i(p) = \min\{ j : 1 \le j \le W, \; \rho_i(p, j + \ell) = 1 \text{ for } \ell = 0, \dots, k-1 \}$.
- **Population and status:** blocks of valid predictions with $F \ge W + k - 1$ (complete window). A block with no such $j$ is an observed **non-hit**. Blocks of shorter traces are censored. An available-follow-up variant counts a hit as soon as it is confirmed and leaves the rest censored.
- **Pooled outputs:** `lead_hit_rate` = hits / (hits + non-hits), plus the median and mean lead among hits (`lead_median`, `lead_mean`). The hit rate is always reported with the lead, and it is the primary output, because the lead values are conditional on a hit.
- **Parameters:** $W = 3$, $k = 2$.
- **Direction:** the hit rate is higher-better. The lead itself is descriptive: a larger lead is not automatically better (nep-evaluation 7.5). **Conditional:** lead values are conditional on a hit.
- **Source:** project-context M8; nep-evaluation 7.5.
- **Failure modes:** a model with few hits can still show a large conditional lead. The lead is counted in snapshots, so it depends on how often snapshots were captured (P7).

#### A8. Anticipation lead in changed lines (LeadLines)

- **Key / version:** `lead_lines` / `lead_lines_v1`. **Family:** anticipation. **Unit:** predicted block.
- **Question:** How much editing did the developer do between the anchor and the start of the predicted block's first lasting run?
- **Formula:** for a block with $\mathrm{Lead}_i(p) = j$: $\mathrm{LeadLines}_i(p) = c_{i,j} = \sum_{\ell=1}^{j} d(y_{i,\ell-1}, y_{i,\ell})$. This includes the transition that introduces the block, as in the explorer.
- **Population and status:** the same blocks and the same hit and non-hit rules as M8. It reports the same hit rate, plus the median and mean among hits. The primary output is `lead_lines_median`, because line counts are heavy-tailed. The hit rate is not its primary output: it is identical to M8's.
- **Parameters:** $W$ and $k$ as M8.
- **Direction:** descriptive. **Conditional:** on a hit.
- **Source:** explorer, "Durable anticipation lead in changed lines".
- **Failure modes:** which block counts as a hit still depends on $k$ snapshots, so only the lead's *unit* is free of capture density. P7 tests how far that helps.

### Retention

#### M9. Weighted predicted-edit durability

- **Key / version:** `durability` / `durability_v1` (uses `retention_v1`). **Family:** retention.
- **Question:** Over the next snapshots, how much of what the model proposed is visible in the code?
- **Formula:** $r_{i,h} = \frac{1}{\lvert P_i \rvert} \sum_{p \in P_i} \rho_i(p, h)$, and $\mathrm{Durability}_i = \frac{\sum_{h=1}^{H} \alpha^{h-1} r_{i,h}}{\sum_{h=1}^{H} \alpha^{h-1}}$. Pooled as the macro mean.
- **Population and status:** valid, with $\lvert P \rvert > 0$ and $F \ge H$. Censored if $F < H$; the available-follow-up variant uses $m_i = \min(H, F_i)$ and reports $m_i$. Unavailable if $\lvert P \rvert = 0$.
- **Parameters:** $H = 5$, $\alpha = 0.8$ (from the explorer; project-context allows $0 < \alpha \le 1$).
- **Direction:** higher. **Conditional:** on proposing at least one edit. It does *not* require a match: a block that never appears scores $\rho = 0$.
- **Source:** project-context M9.
- **Failure modes:** it averages over blocks of different sizes equally. It allows partial retention and recovery, so it differs from first-loss survival.

#### M10. Predicted-edit survival over editing progress

- **Key / version:** `survival` / `survival_v1` (uses `retention_v1`). **Family:** retention. **Unit:** predicted block.
- **Question:** Once a predicted block is in the next state, how much further editing does it survive intact?
- **Formula:** blocks enter when $\rho_i(p, 1) = 1$. The event is the first $j \ge 2$ with $\rho_i(p, j) < 1$, at progress $u_{i,j}$. A block still intact at $y_F$ is right-censored at $u_{i,F}$. Kaplan–Meier: $\hat S(B) = \prod_{b \le B} (1 - f_b / n_b)$. Greenwood's formula gives the standard error.
- **Population and status:** entering blocks of valid predictions. A trace with $F = 1$ adds a censored observation at $u = 0$. Ties: at the same $b$, failures are counted before censorings, so a block censored at $b$ is still at risk there.
- **Pooled outputs:** $\hat S(B)$ for $B \in \{2, 5, 10, 20\}$ changed lines (`survival_b{B}`), with `survival` $= \hat S(10)$ as the primary output, the number of entering blocks, and counts of events and censorings. An $\hat S(B)$ beyond the largest observed progress is unavailable.
- **Direction:** higher. **Conditional:** on entering, that is, on being present at the immediate target.
- **Source:** project-context M10; nep-evaluation 7.6.
- **Failure modes:** Kaplan–Meier assumes censoring is unrelated to the event. When a developer moves on because the edit was abandoned, that assumption fails (P6). A later restoration does not undo the first failure. A model with few entering blocks can still show high survival.

#### A6. Rollback at $H$

- **Key / version:** `rollback_at_h` / `rollback_v1` (uses `retention_v1`). **Family:** retention. **Unit:** predicted block.
- **Question:** Of the predicted blocks that are in the next state, what share are gone at checkpoint $H$?
- **Formula:** $I_i = \{ p \in P_i : \rho_i(p, 1) = 1 \}$ and $L_i = \{ p \in I_i : \rho_i(p, H) < 1 \}$. Pooled as $\sum \lvert L_i \rvert / \sum \lvert I_i \rvert$.
- **Population and status:** valid, with $F \ge H$. Censored otherwise. Unavailable if $\sum \lvert I \rvert = 0$.
- **Parameters:** $H = 3$.
- **Direction:** lower. **Conditional:** on being present at the immediate target.
- **Source:** explorer, "Rollback rate at H".
- **Failure modes:** it looks only at the checkpoint, so a block removed and restored before $H$ counts as present. Survival (M10) catches that case. Like survival, it is biased when traces end *because* an edit was abandoned: those examples leave the complete-window population, and the value looks better (P6).

#### A7. Line burden at $H$

- **Key / version:** `line_burden` / `burden_v1` (uses `retention_v1`). **Family:** retention. **Unit:** predicted added line.
- **Question:** What share of the lines the model proposed adding either never appear or appear and are then removed within $H$ snapshots?
- **Formula:** for each added line of each predicted insert or replace block, take its retained flag at $h = 1, \dots, H$ (section 3.2). The line is **never seen** ($N$) if it is never retained. It is **later lost** ($L$) if it is retained at some $h$ and not retained at a later $h \le H$. The value is $\frac{\sum (N_i + L_i)}{\sum P^{\text{lines}}_i}$, where $P^{\text{lines}}_i$ counts predicted added lines.
- **Population and status:** valid, with at least one predicted added line and $F \ge H$. Censored if $F < H$. Predicted deletions are not counted.
- **Parameters:** $H = 3$.
- **Direction:** lower. **Conditional:** on proposing added lines.
- **Source:** explorer, "Unmatched or reverted line burden".
- **Failure modes:** a restored line still counts as lost. Deletions are invisible to it.

## 5. Support diagnostics (reported, not assessed as metrics)

These describe the data rather than a model. They are reported next to the metrics that depend on them:

- Scheduled, valid, censored and unavailable counts for each metric.
- No-edit prevalence (with M4 and A3).
- Stable-reference prevalence (with M6).
- The follow-up distribution $F$ (with every temporal metric).

## 6. Expected directions for the construct-validity check (P2)

P2 compares two simulated prediction policies on the same trajectories and checks the sign of $\Delta = \text{metric}(A) - \text{metric}(B)$. These expectations are written down before any assessment runs. A metric fails its construct check when the interval for $\Delta$ excludes zero in the opposite direction on a **key** pair, marked ★.

Policies are defined in the simulator (`src/nep_assess/simulation/policies.py`). They act on latent edit units, which the metrics never see:

- `next_oracle` predicts exactly the next state.
- `stable_oracle` predicts only the next edit units still present through offset $k$.
- `transient_chaser` predicts only the next edit units that are removed before offset $k$.
- `anticipator_2` predicts units that first appear at offset 2 and are then present for $k$ snapshots.
- `hallucinator` predicts plausible units that never appear.
- `over_editor` is `next_oracle` plus extra hallucinated units.
- `wrong_site` is `next_oracle`, with each *inserted* unit's text moved to a different gap. Deletions and replacements stay correct.
- `partial_content` is `next_oracle`, with some added lines corrupted. Sites and operations stay correct.
- `no_change` returns the anchor.
- `realistic(θ)` is a mixture. As $\theta$ rises it includes more true next and future units, and produces fewer hallucinated, misplaced and corrupted ones.

The expected signs refer to the pooled values on the P2 reference scenario, `exploratory_churn`, which contains both lasting and transient edits. They are not claims about every single example. In the other scenarios, P2 reports the same pairs as exploratory.

Legend: `+` means A is higher, `−` means A is lower, `0` means no difference is expected (any $\Delta$ is small), `?` means there is no directional hypothesis (exploratory), and `n/a` means the metric is unavailable for at least one policy.

| Pair (A vs B) | EM₁ | Jacc | F1 | Loc | Cont | FIR | Unnec | Work | Worse | Stable | Fut@W | Exact≤H | Term | Lead hit | Dur | Surv | Rollb | Burden |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a. next_oracle vs no_change | + | + | +★ | + | + | 0 | 0 | +★ | 0 | + | + | + | + | n/a | n/a | n/a | n/a | n/a |
| b. next_oracle vs over_editor | + | + | +★ | + | + | −★ | −★ | + | − | + | + | + | + | + | + | 0 | 0 | −★ |
| c. next_oracle vs wrong_site | + | 0 | +★ | +★ | 0★ | 0 | 0 | + | − | + | + | + | + | + | + | ? | ? | − |
| d. next_oracle vs partial_content | + | + | +★ | 0★ | +★ | 0 | 0 | + | − | + | + | + | + | + | + | ? | ? | − |
| e. stable_oracle vs transient_chaser | ? | ? | ? | ? | ? | 0 | 0 | ? | ? | +★ | + | ? | +★ | + | +★ | +★ | −★ | −★ |
| f. anticipator_2 vs hallucinator | 0 | ? | 0 | ? | ? | ? | ? | ? | ? | 0 | +★ | + | +★ | +★ | + | n/a | n/a | −★ |
| g. realistic(0.8) vs realistic(0.4) | + | + | + | + | + | − | − | + | − | + | + | + | + | + | + | ? | ? | − |

For the descriptive anticipation outputs (Lead and LeadLines values) no sign is claimed. P2 reports their differences as exploratory. The entries chosen to show a deliberate blind spot are part of the check: line Jaccard on pair c, location F1 on pair d, content F1 on pair c, and survival and rollback on pair b. Their **expected** result is 0, so a metric that passes there is confirming its stated limit.

Coverage (A10) does not appear in the table, because every policy above has $P(\text{invalid}) = 0$. P5 tests coverage by varying $P(\text{invalid})$.
