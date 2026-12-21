# Does requiring persistence change next-edit scores?

> **Archived.** This folder is a persistence ablation on DECODE, kept as a record and not developed further.
> Its questions continue in active work, two of them in the same author's follow-up (#15):
>
> - **The three controlled cases** show that one correct next-step insertion scores 1 on edit F1 whether the line is
>   later kept, removed or restored, while stable F1 credits only the line that is kept. The same author's
>   `test_report_horizon_with_exact_next_prediction` in
>   [`tests/unit/test_metrics_stability.py`](../../../tests/unit/test_metrics_stability.py) carries this design forward
>   at the report's horizon, k = 4. `test_ablation_cases.py` still runs with the test suite.
> - **The three-model plan** was not run. The same author's
>   [`model-comparison-follow-up.md`](../../../metric-assessment/decisions/model-comparison-follow-up.md) carries it
>   forward, with unquantized checkpoints, stable F1 at k = 4 and the project's developer split.
> - **The DECODE pilot** asks how much requiring persistence changes next-edit scores.
>   [Metric-assessment notebook 12](../../../metric-assessment/findings/12_report_metrics_on_decode.md) measures this on
>   the cleaned training and validation splits, and the project cites that notebook. The pilot read the whole raw
>   DECODE release (its two `train` shards are DECODE's only split), which includes the project's test developers
>   (DR-03 in [`data_engineering/protocol.md`](../../../data_engineering/protocol.md)), so its numbers stay a record and
>   inform no choice.
>
> **Re-running.** The commands below assume this folder's former location, `evaluation/ablation/`, and the pipeline at
> `a48373b`. Check out the tag that marks that state first: `git checkout eval-ablation-v1`.

## DECODE pilot

Only 2,252 of 6,577 immediate reference blocks (34.2%) satisfied the repository's strict three-snapshot retention rule. The same predictions earned less credit as the required persistence window grew.

| Scoring rule | Eligible reference blocks | Previous snapshot micro-F1 | Exact next snapshot micro-F1 |
|---|---:|---:|---:|
| Immediate edit F1 | 6,577 | 0.1298 | 1.0000 |
| Stable F1 through snapshot 2 | 3,138 | 0.0830 | 0.6460 |
| Stable F1 through snapshot 3 | 2,252 | 0.0688 | 0.5101 |

We grouped cached DECODE train rows by developer and outcome completion ID, dropped missing fields, excluded timestamp ties, sorted by edit time and collapsed consecutive identical file states. We used the final five states per eligible stream, each at most 10,000 characters. This left 1,905 windows from 513 developers. The second state is the anchor. The previous-state baseline predicts a reversal to the first state. The oracle copies the third state using future knowledge solely to check the metric. Both predictions stay fixed across all three rows.

Every predicted block stays in the precision denominator. With the oracle, all stable blocks match, but predictions of transient blocks still cost precision. This explains why a perfect immediate prediction scores 0.5101 under strict retention. A transient edit may be useful. This pilot measures sensitivity to the definition of success and cannot establish usefulness, boundary accuracy or model generalization. Raw streams may cross task boundaries. The length filter and end-of-stream sampling limit generalization.

In three controlled cases the next edit adds `print(x)`. If the line remains, the prediction gets full immediate and stable credit. If it disappears, or disappears and returns, immediate credit remains one and strict stable credit falls to zero.

From the repo root with the test extra installed, run `.venv/bin/python evaluation/ablation/pilot.py` using the locally cached DECODE revision specified in the script. Run `.venv/bin/python -m pytest evaluation/ablation/test_cases.py` for the controlled cases.

## Three-model experiment pending GPU inference

Run `.venv/bin/python evaluation/ablation/prepare.py` to regenerate the uploadable copies in `outputs/ablation/`. They use the public pipeline at a48373b and override its synthetic template with the selected model and dataset. Use a fresh Colab T4 runtime per model.

1. In the first code cell of inference.ipynb, set MODEL to qwen, mistral or deepseek and replace the dataset placeholder with the shared export folder containing trajectories.jsonl and manifest.yaml. Use the same developer-disjoint test split throughout. Run all cells. Keep each run ID for resume.
2. Run scoring_v1.ipynb with the same MODEL and dataset folder. Record the scoring ID. Repeat for all three models.
3. In analysis_v1.ipynb replace SELECT_IDS with the three actual (run_id, scoring_id) pairs. Compare immediate edit F1 and stable F1 at k=3. Report coverage, parsing failures, context truncation and complete follow-up counts by model. Check rankings on common valid anchors with three future states before attributing differences to persistence. Use developer-clustered intervals for paired comparisons.

All three base checkpoints use 4-bit weights, float16 compute, batch size one, greedy decoding, cap three, and the same token budgets. This controls precision across models. The original Qwen float32 dry run is outside this comparison. Model identity varies jointly with parameter count and pretraining. No model results are available yet.
