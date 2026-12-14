# DECODE: Published Dataset Statistics and Prior Knowledge

**Source:** Liang et al. (2026), [arXiv:2607.25130v3](https://arxiv.org/html/2607.25130v3), revised 27 October 2026. Scope: dataset construction, descriptive statistics, developer behavior and edit-prediction benchmarks. Derived values are marked **(D)**. No raw-data analysis was performed.

## 1. Dataset composition

| Metric | Value |
|---|---:|
| Before–after code pairs | 53,614 |
| Edit trajectories | 5,831 |
| Unique developers | 1,141 |
| Original developer pool | 4,110 |
| Completion models | 20 |
| Programming languages | 3 |
| Pairs per developer, mean (D) | 47.0 |
| Trajectories per developer, mean (D) | 5.11 |
| Pairs per trajectory, mean (D) | 9.19 |
| Developers retained (D) | 27.8% |

Source: [§3.1–3.2, Appendix A](https://arxiv.org/html/2607.25130v3#S3).

### Programming languages

```text
Python       ██████████████████████████████  40,390  75.33%
JavaScript   ██████                           7,993  14.91%
TypeScript   ████                             5,231   9.76%
```

Denominator: 53,614 pairs; percentages (D). The three languages represent well over half of the source extension's available completions. Source: §3.2, Appendix A.1/A.3.

### Development contexts

```text
Data analysis / visualization  ████████████████████  1,285  22.0%
Web development                ██████████████████    1,179  20.2%
Machine learning               ██████████████          901  15.5%
Web scraping                   ███████████             706  12.1%
User interfaces                █████████               609  10.4%
File processing                ███████                 451   7.7%
Backend development            ██████                  371   6.4%
Game development               ███                     204   3.5%
Testing                        ██                      125   2.1%
```

Denominator: 5,831 trajectories; percentages (D). GPT-4o-mini provided context labels. Source: §3.2, Appendix A.3/D.1.

### Completion origin

| Trigger | Trajectories | Share (D) |
|---|---:|---:|
| Code | 5,134 | 88.0% |
| Natural-language comments | 697 | 12.0% |

Source: Appendix A.3. Appendix A.1 lists all 20 model identifiers; per-model counts are not tabulated. Source-model identifiers: `gpt-4o-mini-2024-07-18`, `llama-3.1-70b-instruct`, `llama-3.1-405b-instruct`, `codestral-2405`, `deepseek-coder-fim`, `gemini-1.5-flash-002`, `gemini-1.5-pro-002`, `claude-3-5-sonnet-20240620`, `gpt-4o-2024-08-06`, `gpt-4o-2024-11-20`, `qwen-2.5-coder-32b-instruct`, `claude-3-5-sonnet-20241022`, `gemini-2.0-flash-exp`, `codestral-2501`, `deepseek-coder-v3-fim`, `anonymous-titan`, `gemini-2.0-flash-001`, `gemini-2.0-pro-exp-02-05`, `anonymous-q`, `claude-3-7-sonnet-20250219`.

## 2. Collection, filtering and quality

```text
4,110 developers accepting completions in VS Code
    │  Snapshot after 1 second of inactivity;
    │  discard snapshots within 10 seconds of previous snapshot
    ▼
~78,000 pairs / ~4,000 developers before cleaning
    │  Localize edits: git diff --histogram
    │  6.5M → 772.2K relevant code lines
    │  Clean and redact PII
    ▼
~56,000 pairs / ~1,000 developers (intermediate reported count)
    ▼
53,614 pairs / 1,141 developers / 5,831 trajectories (final)
```

| Filtering / validation | Value |
|---|---:|
| File-header similarity threshold: Python | 0.50 |
| File-header threshold: JS/TS | 0.40 |
| Edits excluded at first/last file line | <2% |
| CodeBERTScore cutoff | 0.68 (0 allowed for complete deletion) |
| Initially extracted snippets meeting cutoff | 67.68% |
| Human validation sample | 125 first/last pairs |
| Edit detection rate | 94.7% |
| Overlap with human-extracted edits | 88.1% |

Source: §3.1, Appendix A.1–A.2. Counts at intermediate stages are rounded in the paper; an exact reconciliation is unavailable. Relevance filtering can truncate trajectories. Observed transitions are not necessarily atomic keystrokes.

## 3. Trajectory and edit magnitude

| Metric | Minimum | Median | Maximum |
|---|---:|---:|---:|
| Snapshots per trajectory | 1 | 4 | 424 |
| Trajectory duration | 1 s | 49.7 min | 283.5 days |
| Initial-to-terminal Levenshtein distance | — | 329 | — |
| Initial completion length (characters) | — | 97 | — |
| Initial completion length (lines) | — | 9 | — |
| Surrounding context (characters) | — | 2,949 | — |

Source: §3.2, Appendix A.3. The paper reports both completion-length medians as written; they should be checked against the raw data. A dash means not reported. The ratio of pairs to trajectories is not necessarily the mean number of adjacent transitions.

```text
Accepted completion       Intermediate snapshots        Terminal state
       y₀ ─────────────────▶ y₁ ──▶ y₂ ──▶ … ──────────▶ yT
       └──────────────────── d(y₀, yT) ───────────────────┘
                             329 (median)
                             d(y₁,y₂): not summarized
```

No consecutive-edit distance quantiles or histogram are supplied. The median 329 is unnormalized, not a full-file distance or a sum of all intervening changes.

## 4. Developer editing behavior

### Edit purposes

```text
Functionality change   ████████████████████████████  56%
Quality improvement    ███████                       14%
Customization          █████                         10%
Removal                █████                          9%
Unexplained remainder  ░░░░░░                        11% (D)
```

The four published percentages total 89%; the remaining share is not identified in the text. Do not interpret it as a validated fifth label or renormalize silently. Source: [§4.2](https://arxiv.org/html/2607.25130v3#S4.SS2).

Label development: 30 manually inspected trajectories, 85 snapshots; GPT-5-mini agreement with humans: 94% on 120 pairs (Appendix B.3).

### First and subsequent edits

```text
                        ┌─ 47.9%  Functionality change
Accepted completion ────┼─ 21.4%  Removal
                        ├─ 18.9%  Quality improvement
                        └─  9.9%  Customization
```

First-edit labels total 98.1% as printed. Selected second-edit transitions: customization → removal 23.4%; customization → quality improvement 11.8%; quality improvement → removal 14.0%; functionality change → removal 12.2%; functionality change → quality improvement 14.9%; removal → functionality change 40.3%. The figure displays frequent second-edit transitions (≥10%); it is not a complete transition matrix. Source: [Figure 4](https://arxiv.org/html/2607.25130v3/x6.png), §4.2.

### Edit timing

Mean elapsed time after acceptance by purpose (not inter-edit gaps):

```text
Removal                ████████                 23.6 min
Quality improvement    ██████████               28.3 min
Customization          █████████████████        49.3 min
Functionality change   ████████████████████     59.2 min
```

- 31% of completions are abandoned within 15 minutes; edit volume falls sharply around that point.
- 36% of terminal code has <5% developer-added code.
- Original completion retention is bimodal, concentrated near 0% and 100%.
- Edit locations are comparatively even in the interior, with peaks at both ends, especially the end.

Original distribution plots: [edit volume over time](https://arxiv.org/html/2607.25130v3/x3.png), [AI-code retention](https://arxiv.org/html/2607.25130v3/x4.png), [developer additions](https://arxiv.org/html/2607.25130v3/x5.png), [edit locations](https://arxiv.org/html/2607.25130v3/x10.png). Sources: §4.2, Appendix B.2.

### Statistical tests

| Comparison | Statistic | p-value | Effect |
|---|---|---|---|
| Edit purpose across source models | χ²=320.7 | <0.001 | Cramér's V=0.05 |
| Retention across models | H=31.5 | 0.04 | η²=0.002 |
| Developer additions across models | H=57.3 | <0.001 | η²=0.007 |
| Timing across edit purposes | H=394.5 | <0.001 | — |
| Position vs. elapsed time | Pearson r=-0.12 | <0.0001 | Weak negative |

Retention/addition tests use Kruskal–Wallis with Benjamini–Hochberg correction. Source: §4.2, Appendix B.2.

### Published metric definitions

Let `d(a,b)` denote Levenshtein distance and `I`, `D`, `R` the insertion, deletion and replacement counts.

- Retention: `1 - (D(y0,yT) + R(y0,yT)) / len(y0)`.
- Developer additions: `I(y0,yT) / len(yT)`.
- Edit volume: sum of `d(yt-1,yt)` across developers within a time bin.
- Relative edit position: operation index divided by preceding snippet length.

Source: Appendix B.1, Figure 8. Empty terminal snippets require explicit handling for the additions metric.

## 5. Published modeling subsets and benchmarks

The paper predicts the **terminal snippet**, not necessarily the immediate next edit. Its generation subset excludes empty terminal snippets (4,710 trajectories remain; 1,121 excluded, 19.2% (D)), truncates to the first 10 minutes, and creates 23,874 input-to-terminal pairs. Developer-disjoint train/dev/test split: 80/10/10%. Synthetic benchmark: 15 Python HumanEval-derived tasks, five per non-removal edit purpose. No functional tests for DECODE-Real. Sources: §5.1, Appendix C.1.

**Experimental configuration:** five frontier models and six LoRA-trained model families/checkpoints; three few-shot examples; three training epochs; batch size 32; rank 16, alpha 32; AdamW, BF16, warmup 0.03, context 4,096; learning-rate sweep 5e-6, 1e-5, 5e-5. Selected rate 5e-5 for Qwen2.5-Coder-3B and both Qwen3 models, 1e-5 for the remaining three. Beam sampling: three beams, temperature 0.7; generation token cap based on the 95th percentile of training target lengths. Hardware: A100-80GB and L40S. Source: §5.1, Appendix C.1.

### Similarity by edit purpose (base → fine-tuned; final scores calculated)

| Purpose | Real Lev. | Real CodeBERT | Real CodeBLEU | Synthetic Lev. |
|---|---|---|---|---|
| Customization | .35 → .60 | .71 → .88 | .40 → .54 | .51 → .83 |
| Quality | .31 → .49 | .69 → .85 | .42 → .55 | .45 → .75 |
| Functionality | .27 → .39 | .66 → .78 | .34 → .40 | .47 → .54 |

Source: Table 2. Functionality has the smallest gains across all four metrics.

### Similarity by model (base → fine-tuned; final scores calculated)

| Model | Real Lev. | Real CodeBERT | Real CodeBLEU | Synthetic Lev. |
|---|---|---|---|---|
| Qwen2.5-Coder-3B | .29→.47 | .72→.82 | .36→.44 | .32→.70 |
| Qwen2.5-Coder-7B | .36→.50 | .76→.82 | .41→.46 | .77→.77 |
| Qwen3-4B | .34→.48 | .72→.81 | .38→.44 | .32→.73 |
| Qwen3-8B | .47→.49 | .80→.81 | .44→.46 | .61→.72 |
| Llama3.2-3B | .24→.48 | .65→.81 | .30→.45 | .31→.60 |
| Gemma-3-4B | .16→.43 | .45→.77 | .23→.40 | .53→.73 |

Source: Table 3. Gemma is labeled PT in Table 3 and IT in §5.1; verify checkpoint before reproduction.

### Synthetic correctness and error analysis

| Model | §5.2 text | Figure 5 |
|---|---:|---:|
| Claude-Sonnet-5.5 | .71 | .72 |
| DeepSeek-v3.2 | .69 | .69 |
| Qwen3-8B fine-tuned | .53 | .57 |
| Qwen2.5-Coder-3B fine-tuned | .51 | .50 |

Other Figure 5 scores: Qwen3-4B .50; GPT-5.4 .48; Qwen2.5-Coder-7B .39; Llama3.2-3B .37; Llama3.3-70B-Instruct .33; Gemma-3-4B-PT .22; Qwen3-Coder-Next .13. The prose lists GPT-5.2 instead of GPT-5.4; these are source inconsistencies.

- Frontier-model errors: 71% undo developer edits; top two models' errors: 8/12 incomplete states, 4/12 more complete states.
- Unnecessary edits: 3.5 lines (frontier) versus 1.5 (fine-tuned), on average.
- 26% of errors involve leaving the developer's edit unchanged (context: fine-tuned models).
- Fine-tuned errors on incomplete states: 10 incorrect implementations, 6 reversions, 4 failures to continue. On seemingly complete states: 6 incorrect changes, 2 unchanged.
- Synthetic judge: Krippendorff's α=.84, validated on 25 generations; rubric 0–3, reported correctness normalized to 0–1.

Source: §5.1–5.2, Appendix C.1, [Figure 5](https://arxiv.org/html/2607.25130v3/x7.png).

## 6. Implications for next-edit prediction and missing statistics

Distinguish the paper's snippet/terminal prediction setting from full-file/adjacent prediction. Compute independently: adjacent and normalized edit distances (quantiles/histograms), inter-edit gaps, per-developer pair counts, trajectory-length quantiles, token lengths, disjoint edit spans, operation composition, reversion frequency and edit retention. Do not infer their distributions from published medians or aggregate counts. Dataset selection limits generalizability to accepted AI completions in three languages; snapshots may omit short-lived edits. Code similarity is not functional correctness.

## References

1. Liang, J. T., Bairathi, M., Chi, W., Talwalkar, A., Subramani, N., & Chen, V. (2026). *How do developers edit AI-generated code, and how well do LLMs infer their edits? Insights from 53.6K developer edits*. arXiv:2607.25130v3. https://arxiv.org/abs/2607.25130v3
2. [DECODE dataset card](https://huggingface.co/datasets/jtliang/decode) (supplementary metadata: 114 MB, Parquet; research access requires approval). The original data were not accessed.
