# Findings: the GPU test run and the real example tables

Date: 2026-12-20 (UTC). Design: [`2026-12-18-sft-training-target-design.md`](../../docs/superpowers/specs/2026-12-18-sft-training-target-design.md), cited as "spec N".

This note reports what was measured before any real training: one short run of all of `02_train` on the GCP T4 (DeepSeek family), and the label check on the example tables of both families.

## 1. Main findings

1. **The pipeline works from start to end on the T4.** The smoke test, six search trials, both decisions, the budget, six main runs and the completion file all finished. A reboot in the middle of a main run resumed by itself.
2. **The stop rule fails for both families.** Arm B's label is the unchanged file on 52.7% (DeepSeek) and 51.4% (Qwen) of training examples. The limit is 25% (spec 5.12). Training must not start until this is settled.
3. **The T4 is about three times slower than the design assumed:** about 1,840 examples per hour, against 5,400 (spec 5.8). The 32-hour budget gives 0.67 passes over the data, not 2.
4. **DeepSeek needs a microbatch of 2 on the T4.** A microbatch of 4 goes over the memory limit.
5. **T4 machines are scarce.** 16 of 17 US zones had none on the evening of the test.

The models of this test saw 96 examples each. Their losses say nothing about arm A against arm B.

## 2. What was run

| | |
|---|---|
| Model | `deepseek-ai/deepseek-coder-1.3b-base`, revision `c919139c`, fp16, LoRA with 14,991,360 trainable parameters |
| Machine | `n1-standard-4` with one Tesla T4 (15.64 GB), zone `us-west3-b`, no public IP |
| Software | NVIDIA driver 580.196, CUDA 13.2, torch 2.15.0, transformers 5.24.1, Python 3.11.14 |
| Data | Export `de-v2.0-dedb4b9b020f`, the same export as the saved data-engineering run `de-v2.0-labels-run_0007` |

The test used smaller values than the real settings, so that every phase ran in a short time:

| Setting | Real | Test |
|---|---:|---:|
| `search.examples` | 2,000 | 32 |
| `validation_interval_examples` | 1,000 | 32 |
| `validation_anchors` | 500 | 64 |
| `checkpoint_interval_min` | 20 | 1 |
| `optimizer.warmup_steps` | 30 | 2 |
| `budget.gpu_hours` | 32 | 0.8 |
| `budget.margin_hours` | 2.5 | 0 |
| Timed steps in the smoke test | 20 | 8 |

## 3. Training on the T4

### 3.1 Memory

The limit is 90% of the GPU, 14.07 GB.

| Microbatch | Peak reserved memory, worst case | Result |
|---:|---:|---|
| 4 | 14.45 GB | Refused by the smoke test |
| 2 | 10.85 GB | Passed |

In the search trials and main runs, the peak was between 8.8 and 9.6 GB. `training/configs/deepseek.yaml` now has `microbatch: 2`.

### 3.2 Speed

| Measurement | Value |
|---|---:|
| Smoke test: training, mean of 7 steps | 1.54 s per example |
| Search and main runs: training, mean of 48 steps | 1.70 s per example |
| Predicted over the whole training table | **1.72 s per example** |
| Smoke test: validation | 0.47 s per example |

- **How the prediction was made.** The step time of the 48 steps was fitted as a straight line on the number of padded tokens in the step (r = 0.99, largest error 1.9 s). One step is 16 examples. The test steps had 28,342 padded tokens on average, and the whole table has 28,529, so the prediction stays inside the measured range.
- **Examples per hour with the real validation settings:** 3600 / (1.72 + 0.47 × 500 / 1000) = **about 1,840**. The smoke test alone would give about 2,030.
- **`02_train` takes its speed from the smoke test.** A speed measured on few steps can be 10% off, as here. The real setting times 20 steps.

**Why the design's estimate was too high.** It counted the current file and the target, about 3,100 characters per example (spec 5.8). The prompt also holds up to three earlier edits. The measured mean is 4,065 characters, or 1,384 tokens. Padding raises this to 1,782 tokens at a microbatch of 2. Length explains a factor of about 1.7. The rest is probably an assumed speed per token that was too high; the design does not state one, so this cannot be checked.

### 3.3 What the budget buys

Computed with `budget_examples` in `src/nep_train/plan.py`, at 1,840 examples per hour, a 2.5-hour margin, and an assumed 0.35 hours for the real smoke test. The search takes about 6.5 hours.

| `gpu_hours` | Examples per run (E) | Passes | Expected hours used | Cost at list prices |
|---:|---:|---:|---:|---:|
| 32 (current) | 6,944 | 0.67 | 27 | $15–20 |
| 43 | about 10,300 | 1.0 | 38 | $21–28 |
| 60 | 15,552 | 1.5 | 55 | $30–40 |
| 77 | 20,656 | 2.0 (the cap) | 72 | $39–52 |

- The expected hours are lower than the budget for two reasons: the margin is not spent, and the two winning trials continue as main runs, while the formula does not subtract their 2,000 examples.
- The cost uses the design's list prices, $0.54–0.73 per hour. It leaves out the disk (about $0.35 per day) and scoring ($7–9). No bill has been checked yet.
- The machine stops itself 36 hours after its latest start (`NEP_MAX_RUN_DURATION`). A longer run needs a higher value, or a restart in the middle.

**A possible saving, not implemented.** Microbatches are formed in data order, so short and long examples are padded together. Sorting the 16 examples of a step by length before splitting them would cut the padded tokens by 18%. The fitted line then gives 1.35 s per example, about 2,280 examples per hour, and 2 passes at about 63 `gpu_hours`. Each step would still train on the same 16 examples. This is a prediction, not a measurement.

### 3.4 Stability

- **Skipped steps:** 0 of 48. The fp16 loss scale stayed at 65,536 in every run. The runs are too short (2 to 6 steps) to show how it behaves over thousands of steps.
- **Resume.** The machine was rebooted at 02:30:49 UTC, when `deepseek-A-s1` had logged 4 steps and its latest checkpoint was at step 2. The log recorded `interrupted by SIGHUP`, not a failure. The job resumed at 02:31:53, about one minute later, and the run finished with all 6 steps in order.
- **Failure.** When the smoke test refused a microbatch of 4, the machine shut itself down. The next start did not retry the failed job.

### 3.5 Run results, for the record

| Run | Learning rate | Steps | Validation NLL on changed tokens, per check |
|---|---:|---:|---|
| `A-s0-lr1e-05` | 1e-5 | 2 | 0.6188 |
| `A-s0-lr3e-05` | 3e-5 | 2 | 0.6187 |
| `A-s0-lr1e-04` | 1e-4 | 2 | 0.6193 |
| `B-s0-lr1e-05` | 1e-5 | 2 | 0.5097 |
| `B-s0-lr3e-05` | 3e-5 | 2 | 0.5117 |
| `B-s0-lr1e-04` | 1e-4 | 2 | 0.5210 |
| `A-s0` | 3e-5 | 6 | 0.6187, 0.6193, 0.6194 |
| `A-s1` | 3e-5 | 6 | 0.6189, 0.6184, 0.6179 |
| `A-s2` | 3e-5 | 6 | 0.6187, 0.6182, 0.6180 |
| `B-s0` | 1e-5 | 6 | 0.5097, 0.5107, 0.5121 |
| `B-s1` | 1e-5 | 6 | 0.5095, 0.5105, 0.5114 |
| `B-s2` | 1e-5 | 6 | 0.5097, 0.5104, 0.5117 |

Do not compare the arms on these numbers: each arm is validated on its own labels. The chosen learning rates come from 32 examples per trial and must not be reused.

## 4. The example tables

Both tables were built on CPU from the export, with the real settings: 1,024 output tokens, 4,096 input tokens, up to three earlier edits, label window k = 2.

| Training anchors | DeepSeek | Qwen |
|---|---:|---:|
| All in the train split | 29,005 | 29,005 |
| Removed: follow-up not observed | 4,382 | 4,382 |
| Removed: target longer than the output budget | 11,580 | 10,794 |
| Removed: prompt too long | 2,708 | 1,324 |
| Removed: round trip fails | 2 | 3 |
| **Kept, per arm** | **10,333 (35.6%)** | **12,502 (43.1%)** |

| Tokens per training example, arm A | DeepSeek | Qwen |
|---|---:|---:|
| Prompt, mean | 907 | 813 |
| Target, mean | 477 | 442 |
| Total, mean | 1,384 | 1,255 |
| Total, 90th percentile | 2,293 | 2,190 |
| Total, largest | 5,037 | 4,934 |

- Each arm has 500 validation examples in each family. The training anchors come from 2,561 trajectories.
- The families keep different anchors, because their tokenizers differ. Results are compared within a family only.
- **DeepSeek tokenizer:** it loads as a fast tokenizer and marks a deletion on exactly the right token in the four cases tried: the middle, top and end of a file, and after non-ASCII text.

## 5. The label check

| Share of training examples | DeepSeek | Qwen | Limit |
|---|---:|---:|---:|
| B's label is the unchanged file | **52.7%** | **51.4%** | 25% |
| B's label differs from `y_1` | 84.7% | 84.8% | |

| Edit blocks, by what `y_2` does to them | DeepSeek | Qwen |
|---|---:|---:|
| Unchanged | 44.0% | 45.7% |
| Partly kept | 45.6% | 43.8% |
| Replaced | 5.8% | 5.5% |
| Undone | 4.7% | 4.9% |
| Dropped from B's label (all except unchanged) | 56.0% | 54.3% |

The median step changes 4 lines, and about 80% of steps change fewer than 10 lines.

**What the labels themselves score,** as if each label were a model's answer:

| Metric | DeepSeek: `y_1` (arm A) | DeepSeek: B's label | Qwen: `y_1` (arm A) | Qwen: B's label |
|---|---:|---:|---:|---:|
| Edit F1 (h = 1) | 1.000 | 0.606 | 1.000 | 0.625 |
| Stable F1 (k = 2) | 0.609 | 0.995 | 0.628 | 0.995 |
| Stable F1 (k = 3) | 0.540 | 0.911 | 0.557 | 0.910 |
| Stable F1 (k = 4) | 0.490 | 0.847 | 0.506 | 0.846 |
| Future@W | 0.477 | 0.591 | 0.487 | 0.601 |

- **Observation.** The two labels are clearly different targets, and each scores best on its own kind of metric.
- **Interpretation.** With half of its labels unchanged, arm B would mostly learn to make no edit. A difference between the arms could then come from how often a model abstains, not from what it learned about durable edits.
- **No re-run of data engineering fixes this,** according to its run note: better labels leave the texts the same, and by its rough proxy, a coarser clock reaches 25% only by dropping about 71% of the anchors.
- **`02_train` does not enforce the stop rule.** It ran in this test although `01_label_check` had failed. The rule is kept by the person who starts the run.

## 6. The GCP machine

| Measurement | Value |
|---|---|
| GPU quota | 1 in total. T4 and L4: 1 each in `us-central1`, `us-east1`, `us-east4`, `us-west1` |
| T4 stock, evening of 2026-12-19 (US time) | Found in 1 of 17 US zones (`us-west3-b`) |
| Restarts after a stop | 2 of 2 got the T4 back. Both came within three minutes of the stop |
| First install of the environment | About 2 minutes |
| Disk in use, with the model and the environment | 30 GB of 97 GB |
| Machine time for the whole test | About 1.7 hours, about $1 at list prices |

- **Public IP addresses are forbidden** by the organization's policy. The machine downloads through a NAT gateway, and ssh goes through Google's IAP tunnel.
- **A stopped machine gives its T4 back.** A start after days, not minutes, was not tested and may fail.

## 7. This computer

- Building the DeepSeek table takes about 25 minutes, and the Qwen table about 12 minutes.
- Build them one after the other. With both at once, the 14.8 GB of memory ran low and the builds were stopped.

## 8. Not tested

- Scoring (`03_score`). Its four settings are still open.
- The Qwen family on a GPU. The design's L4 estimate (9,000 examples per hour) rests on the same example length as the T4 estimate, so it may also be too high. Its smoke test must confirm it.
- A long fp16 run, and 32 or more hours without a break.
- `gcp.sh delete`, and the L4 machine on GCP.

## 9. Decisions needed before training

1. **The stop rule:** change arm B's label rule, change the limit, or stop here (section 5).
2. **The GPU budget for DeepSeek:** keep 32 hours and accept 0.67 passes, or pay for more (section 3.3).
3. **Length sorting inside a step:** adopt it or not. It must be decided before the search, because all runs of a family need the same code (section 3.3).

## 10. Where the raw results are

These folders are on the computer that ran the test and are not in git:

- `data/gcp-pull/`: the decisions, step metrics, validation records, environments, adapters and logs of the test run. The test table has `table_sha256` `42595589…`, and the finished runs used commit `51cc292`, a local test branch that differed from `feat/fine-tuning` only in the values of section 2 and the microbatch.
- `data/training/<family>/examples/`: the real tables. `table_sha256` is `0ea10960…` for DeepSeek and `86a88342…` for Qwen.
- `data/training/logs/01-<family>.ipynb`: the executed label checks.

The step metrics of the refused attempt with a microbatch of 4 were overwritten by the second attempt. Only its peak memory is kept, in the log.
