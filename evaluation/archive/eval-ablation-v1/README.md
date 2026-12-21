# Does requiring persistence change next-edit scores?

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
